/* Probe the actual compiled emissivity object independently of photon transport. */
#include "decs.h"
double powerlaw_p=3., powerlaw_gamma_min=25., powerlaw_gamma_max=1.e7;
/* Nonthermal branch is compiled but not selected in this thermal-only probe. */
double kappa_w(double Thetae,double kappa) { return Thetae*(kappa-3.)/kappa; }
int main(void) {
  init_emiss_tables();
  radiation_params rp={0};
  double ts[]={20.,50.,106.},bs[]={60.,1500.},xs[]={.01,.1,1.,10.,100.,1000.,10000.};
  printf("ne,thetae,B_G,nu_Hz,angle_rad,jnu_C,int_jnu_C\n");
  for(int t=0;t<3;t++)for(int b=0;b<2;b++)for(int x=0;x<7;x++)for(int k=1;k<=3;k++) {
    double ne=1.e9,te=ts[t],B=bs[b],nu=EE*B*te*te/(9.*M_PI*ME*CL)*xs[x],angle=k*M_PI/6.;
    printf("%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",ne,te,B,nu,angle,
           jnu(nu,ne,te,B,angle,&rp),int_jnu(ne,te,B,nu,&rp));
  }
  return 0;
}
