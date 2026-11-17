/* Device implementation; keep the existing XorShift64 uniform RNG pool. */
#ifdef FIX_CLASS
FixStyle(bd/sphere/kk,FixBDSphereKokkos)
FixStyle(bd/sphere/kk/device,FixBDSphereKokkos)
#else
#ifndef LMP_FIX_BD_SPHERE_KOKKOS_H
#define LMP_FIX_BD_SPHERE_KOKKOS_H
#include "fix_bd_sphere.h"
#include "kokkos_type.h"
#include <Kokkos_Random.hpp>
namespace LAMMPS_NS {
class FixBDSphereKokkos : public FixBDSphere {
 public:
  FixBDSphereKokkos(class LAMMPS *, int, char **);
  ~FixBDSphereKokkos() override = default;
  void init() override;
  void initial_integrate(int) override;
  void post_force(int) override;
  void final_integrate() override;
  // NVCC requires the enclosing method of an extended lambda to be public.
  template<bool ACTIVE> void post_force_impl();
 private:
  class AtomKokkos *atomKK;
  Kokkos::Random_XorShift64_Pool<LMPDeviceType> rand_pool;
};
}
#endif
#endif
