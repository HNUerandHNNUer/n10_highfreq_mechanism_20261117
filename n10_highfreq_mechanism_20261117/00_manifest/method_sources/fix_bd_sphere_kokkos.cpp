#include "fix_bd_sphere_kokkos.h"
#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include <type_traits>
#include <cmath>
using namespace LAMMPS_NS;

// Refuse a mixed/single-precision Kokkos build rather than silently lose accuracy.
static_assert(std::is_same<X_FLOAT,double>::value &&
              std::is_same<V_FLOAT,double>::value &&
              std::is_same<F_FLOAT,double>::value,
              "bd/sphere/kk requires double precision X, V and F storage");

FixBDSphereKokkos::FixBDSphereKokkos(LAMMPS *lmp, int narg, char **arg) :
  FixBDSphere(lmp,narg,arg)
{
  kokkosable=1;
  atomKK=static_cast<AtomKokkos *>(atom);
  execution_space=ExecutionSpaceFromDevice<LMPDeviceType>::space;
  // Each callback syncs only its own read set and marks its writes explicitly.
  datamask_read=EMPTY_MASK;
  datamask_modify=EMPTY_MASK;
  rand_pool=Kokkos::Random_XorShift64_Pool<LMPDeviceType>(seed+comm->me);
}
void FixBDSphereKokkos::init()
{
  FixBDSphere::init();
  if (atom->map_style != 1)
    error->all(FLERR,"Fix bd/sphere/kk requires atom_modify map array before read_data");
  if (domain->triclinic)
    error->all(FLERR,"Fix bd/sphere/kk supports orthogonal boxes only");
}
void FixBDSphereKokkos::initial_integrate(int)
{
  atomKK->sync(execution_space,X_MASK|V_MASK|MASK_MASK);
  auto x=atomKK->k_x.view<LMPDeviceType>();
  auto v=atomKK->k_v.view<LMPDeviceType>();
  auto mask=atomKK->k_mask.view<LMPDeviceType>();
  const double dt_l=dt;
  const int gbit=groupbit;
  using Policy=Kokkos::RangePolicy<LMPDeviceType>;
  Kokkos::parallel_for("FixBDSphereKK::initial",Policy(0,atom->nlocal),KOKKOS_LAMBDA(int i) {
    if (mask(i)&gbit) {
      x(i,0) += dt_l*v(i,0);
      x(i,1) += dt_l*v(i,1);
      x(i,2) += dt_l*v(i,2);
    }
  });
  atomKK->modified(execution_space,X_MASK);
}
void FixBDSphereKokkos::post_force(int)
{
  if (Fext == 0.0) post_force_impl<false>();
  else post_force_impl<true>();
}
template<bool ACTIVE>
void FixBDSphereKokkos::post_force_impl()
{
  atomKK->sync(execution_space,X_MASK|F_MASK|MASK_MASK|(ACTIVE ? TAG_MASK : EMPTY_MASK));
  if (ACTIVE) atomKK->k_map_array.template sync<LMPDeviceType>();
  auto x=atomKK->k_x.view<LMPDeviceType>();
  auto f=atomKK->k_f.view<LMPDeviceType>();
  auto tag=atomKK->k_tag.view<LMPDeviceType>();
  auto mask=atomKK->k_mask.view<LMPDeviceType>();
  auto d_map=atomKK->k_map_array.template view<LMPDeviceType>();
  const tagint max_tag=atomKK->map_tag_max;
  const int nall=atom->nlocal+atom->nghost;
  const int gbit=groupbit, chain=mchain;
  const double nf=noise_factor, active=Fext;
  const double outer=wall_outer, inner=wall_inner, cutoff=rc, pref=wall_prefactor;
  const double lx=domain->xprd, ly=domain->yprd, lz=domain->zprd;
  const double hx=0.5*lx, hy=0.5*ly, hz=0.5*lz;
  const int periodic_x=domain->xperiodic, periodic_y=domain->yperiodic, periodic_z=domain->zperiodic;
  auto pool=rand_pool;
  using Policy=Kokkos::RangePolicy<LMPDeviceType>;
  Kokkos::parallel_for("FixBDSphereKK::force",Policy(0,atom->nlocal),KOKKOS_LAMBDA(int i) {
    if (!(mask(i)&gbit)) return;
    auto rng=pool.get_state();
    const double rx=rng.drand()-0.5, ry=rng.drand()-0.5, rz=rng.drand()-0.5;
    pool.free_state(rng);
    // Preserve the GPU version's custom-force accumulation order.
    double fx=rx*nf, fy=ry*nf, fz=rz*nf;
    if (ACTIVE) {
      const tagint id=tag(i);
      const int remainder=id % chain;
      if (remainder != 0 && remainder != 1) {
        if (id <= 1 || id >= max_tag)
          Kokkos::abort("bd/sphere/kk: invalid chain neighbour ID");
        const int prev=d_map(id-1), next=d_map(id+1);
        if (prev < 0 || next < 0 || prev >= nall || next >= nall)
          Kokkos::abort("bd/sphere/kk: missing chain neighbour; check IDs, mchain, ghost cutoff");
        double dx=x(next,0)-x(prev,0), dy=x(next,1)-x(prev,1), dz=x(next,2)-x(prev,2);
        // Match Domain::minimum_image's 16-box guard; also reject infinities
        // instead of allowing an infinite device-side wrapping loop.
        if ((periodic_x && (dx>16.0*lx || dx< -16.0*lx)) ||
            (periodic_y && (dy>16.0*ly || dy< -16.0*ly)) ||
            (periodic_z && (dz>16.0*lz || dz< -16.0*lz)))
          Kokkos::abort("bd/sphere/kk: chain separation exceeds 16 box lengths");
        // Orthogonal minimum image; respect nonperiodic axes as the CPU does.
        // Loops also handle ghosts separated by more than one box length.
        if (periodic_x) { while (dx>hx) dx-=lx; while (dx< -hx) dx+=lx; }
        if (periodic_y) { while (dy>hy) dy-=ly; while (dy< -hy) dy+=ly; }
        if (periodic_z) { while (dz>hz) dz-=lz; while (dz< -hz) dz+=lz; }
        const double length=sqrt(dx*dx+dy*dy+dz*dz);
        if (length>0.0) {
          const double scale=active/length;
          fx+=scale*dx; fy+=scale*dy; fz+=scale*dz;
        }
      }
    }
    const double px=x(i,0), py=x(i,1), pz=x(i,2);
    const double radius=sqrt(px*px+py*py+pz*pz);
    if (radius>0.0) {
      double distance=outer-radius;
      if (distance<=cutoff) {
        const double d=distance<1e-6 ? 1e-6 : distance;
        const double rm=1.0/(d*d), rm3=rm*rm*rm;
        const double coeff=(pref*(2.0*(rm3*rm3)-rm3)*rm)*(d/radius);
        fx-=coeff*px; fy-=coeff*py; fz-=coeff*pz;
      }
      distance=radius-inner;
      if (distance<=cutoff) {
        const double d=distance<1e-6 ? 1e-6 : distance;
        const double rm=1.0/(d*d), rm3=rm*rm*rm;
        const double coeff=(pref*(2.0*(rm3*rm3)-rm3)*rm)*(d/radius);
        fx+=coeff*px; fy+=coeff*py; fz+=coeff*pz;
      }
    }
    f(i,0)+=fx; f(i,1)+=fy; f(i,2)+=fz;
  });
  atomKK->modified(execution_space,F_MASK);
}
void FixBDSphereKokkos::final_integrate()
{
  // V is partially written for a subgroup, so retain the V sync.
  atomKK->sync(execution_space,F_MASK|V_MASK|MASK_MASK);
  auto v=atomKK->k_v.view<LMPDeviceType>();
  auto f=atomKK->k_f.view<LMPDeviceType>();
  auto mask=atomKK->k_mask.view<LMPDeviceType>();
  const double mobility=inv_gamma;
  const int gbit=groupbit;
  using Policy=Kokkos::RangePolicy<LMPDeviceType>;
  Kokkos::parallel_for("FixBDSphereKK::final",Policy(0,atom->nlocal),KOKKOS_LAMBDA(int i) {
    if (mask(i)&gbit) {
      v(i,0)=f(i,0)*mobility;
      v(i,1)=f(i,1)*mobility;
      v(i,2)=f(i,2)*mobility;
    }
  });
  atomKK->modified(execution_space,V_MASK);
}
