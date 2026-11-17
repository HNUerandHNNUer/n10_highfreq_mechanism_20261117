#include "fix_bd_sphere.h"
#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "random_mars.h"
#include "update.h"
#include "utils.h"
#include <cmath>
#include <cstring>
#include <string>
using namespace LAMMPS_NS;
using namespace FixConst;

FixBDSphere::FixBDSphere(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg), random(nullptr)
{
  if (narg != 9)
    error->all(FLERR,"Illegal fix bd/sphere command: fix ID group bd/sphere gamma T Fext seed mchain value");
  gamma = utils::numeric(FLERR,arg[3],false,lmp);
  temperature = utils::numeric(FLERR,arg[4],false,lmp);
  Fext = utils::numeric(FLERR,arg[5],false,lmp);
  seed = utils::inumeric(FLERR,arg[6],false,lmp);
  if (strcmp(arg[7],"mchain") != 0)
    error->all(FLERR,"Fix bd/sphere expects keyword mchain");
  mchain = utils::inumeric(FLERR,arg[8],false,lmp);
  if (!std::isfinite(gamma) || gamma <= 0.0 ||
      !std::isfinite(temperature) || temperature < 0.0 ||
      !std::isfinite(Fext) || mchain < 2)
    error->all(FLERR,"Fix bd/sphere needs finite gamma > 0, T >= 0, Fext and mchain >= 2");
  if (seed <= 0 || static_cast<long long>(seed)+comm->nprocs-1 > 900000000LL)
    error->all(FLERR,"Fix bd/sphere seed plus MPI rank must be between 1 and 900000000");
  random = new RanMars(lmp,seed+comm->me);
  rc = std::pow(2.0,1.0/6.0);
  wall_epsilon = 100.0;
  inv_gamma = 1.0/gamma;
  wall_prefactor = 24.0*wall_epsilon;
  time_integrate = 1;
  virial_global_flag = 1;
  virial_peratom_flag = 0;
  thermo_virial = 1;
}
FixBDSphere::~FixBDSphere() { delete random; }
int FixBDSphere::setmask()
{
  return INITIAL_INTEGRATE | POST_FORCE | FINAL_INTEGRATE;
}
void FixBDSphere::init()
{
  if (!atom->tag_enable || atom->map_style == 0)
    error->all(FLERR,"Fix bd/sphere requires atom IDs and an atom map (use atom_modify map array)");
  // Preserve the existing fixed, origin-centred sphere convention.
  r_sphere = domain->xprd*0.5-2.5;
  if (!std::isfinite(r_sphere) || r_sphere <= 0.0)
    error->all(FLERR,"Fix bd/sphere requires x box length > 5");
  wall_outer = r_sphere+rc;
  wall_inner = r_sphere-rc;
  reset_dt();
}
void FixBDSphere::reset_dt()
{
  dt = update->dt;
  if (!std::isfinite(dt) || dt <= 0.0)
    error->all(FLERR,"Fix bd/sphere requires a finite positive timestep");
  noise_factor = std::sqrt(24.0*temperature*gamma/dt);
}
void FixBDSphere::initial_integrate(int)
{
  double **x=atom->x, **v=atom->v;
  const int *mask=atom->mask;
  for (int i=0; i<atom->nlocal; ++i) {
    if (!(mask[i]&groupbit)) continue;
    x[i][0] += dt*v[i][0];
    x[i][1] += dt*v[i][1];
    x[i][2] += dt*v[i][2];
  }
}
void FixBDSphere::post_force(int)
{
  // Compile out chain geometry, modulo and map work for Fext=0.
  if (Fext == 0.0) post_force_impl<false>();
  else post_force_impl<true>();
}
template<bool ACTIVE>
void FixBDSphere::post_force_impl()
{
  // LAMMPS 22Jul2025 takes a std::string in minimum_image(). Passing FLERR
  // in the atom loop constructs a filename string for EVERY interior bead.
  // Cache that diagnostic argument without changing minimum-image arithmetic.
  static const std::string image_source_file=__FILE__;
  double **x=atom->x, **f=atom->f;
  const tagint *tag=atom->tag;
  const int *mask=atom->mask;
  const int nall=atom->nlocal+atom->nghost;
  for (int i=0; i<atom->nlocal; ++i) {
    if (!(mask[i]&groupbit)) continue;
    // Preserve RanMars, rank seed, atom order and three draws even when T=0.
    double fx=f[i][0]+(random->uniform()-0.5)*noise_factor;
    double fy=f[i][1]+(random->uniform()-0.5)*noise_factor;
    double fz=f[i][2]+(random->uniform()-0.5)*noise_factor;
    if (ACTIVE) {
      const tagint id=tag[i];
      const int remainder=id % mchain;
      if (remainder != 0 && remainder != 1) {
        if (id <= 1 || id >= atom->map_tag_max)
          error->one(FLERR,"Fix bd/sphere missing chain neighbour ID: check contiguous IDs and mchain");
        const int prev=atom->map(id-1), next=atom->map(id+1);
        // A missing ghost must never silently remove propulsion.
        if (prev < 0 || next < 0 || prev >= nall || next >= nall)
          error->one(FLERR,"Fix bd/sphere missing chain neighbour: check IDs, mchain and comm_modify cutoff");
        double dx=x[next][0]-x[prev][0];
        double dy=x[next][1]-x[prev][1];
        double dz=x[next][2]-x[prev][2];
        domain->minimum_image(image_source_file,__LINE__,dx,dy,dz);
        const double length=std::sqrt(dx*dx+dy*dy+dz*dz);
        if (length > 0.0) {
          const double scale=Fext/length;
          fx += scale*dx; fy += scale*dy; fz += scale*dz;
        }
      }
    }
    const double px=x[i][0], py=x[i][1], pz=x[i][2];
    const double radius=std::sqrt(px*px+py*py+pz*pz);
    if (radius > 0.0) {
      // Keep BOTH independent cutoff tests and the original distance guard.
      double distance=wall_outer-radius;
      if (distance <= rc) {
        const double d=distance < 1e-6 ? 1e-6 : distance;
        const double rm=1.0/(d*d), rm3=rm*rm*rm;
        const double coeff=(wall_prefactor*(2.0*(rm3*rm3)-rm3)*rm)*(d/radius);
        fx -= coeff*px; fy -= coeff*py; fz -= coeff*pz;
      }
      distance=radius-wall_inner;
      if (distance <= rc) {
        const double d=distance < 1e-6 ? 1e-6 : distance;
        const double rm=1.0/(d*d), rm3=rm*rm*rm;
        const double coeff=(wall_prefactor*(2.0*(rm3*rm3)-rm3)*rm)*(d/radius);
        fx += coeff*px; fy += coeff*py; fz += coeff*pz;
      }
    }
    f[i][0]=fx; f[i][1]=fy; f[i][2]=fz;
  }
}
void FixBDSphere::final_integrate()
{
  double **v=atom->v, **f=atom->f;
  const int *mask=atom->mask;
  for (int i=0; i<atom->nlocal; ++i) {
    if (!(mask[i]&groupbit)) continue;
    // No clipping: neither of the supplied current implementations has it.
    v[i][0]=f[i][0]*inv_gamma;
    v[i][1]=f[i][1]*inv_gamma;
    v[i][2]=f[i][2]*inv_gamma;
  }
}
double FixBDSphere::memory_usage() { return 0.0; }
