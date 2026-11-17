/* Overdamped BD; see OPTIMIZATION_NOTES.md for scope and validation. */
#ifdef FIX_CLASS
FixStyle(bd/sphere,FixBDSphere)
#else
#ifndef LMP_FIX_BD_SPHERE_H
#define LMP_FIX_BD_SPHERE_H
#include "fix.h"
namespace LAMMPS_NS {
class FixBDSphere : public Fix {
 public:
  FixBDSphere(class LAMMPS *, int, char **);
  ~FixBDSphere() override;
  int setmask() override;
  void init() override;
  void reset_dt() override;
  void initial_integrate(int) override;
  void post_force(int) override;
  void final_integrate() override;
  double memory_usage() override;
 protected:
  double gamma, temperature, r_sphere, Fext;
  int mchain, seed;
  double dt, rc, wall_epsilon;
  double inv_gamma, noise_factor, wall_prefactor, wall_outer, wall_inner;
  class RanMars *random;
 private:
  template<bool ACTIVE> void post_force_impl();
};
}
#endif
#endif
