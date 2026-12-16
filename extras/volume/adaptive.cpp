// MISER-style stratification of the transverse coordinates. The shared
// event sweep is defined in the original experiment, methods/strong.cpp.
#include "strong.cpp"
#include <random>
#include <array>
#include <cassert>
namespace {
using vec4 = array<double,4>;
struct Moment{
 int n=0;
 double s=0,ss=0;
 void add(double x){++n;s+=x;ss+=x*x;}
 double sd(){return n<2?1.:sqrt(max(0.,(ss-s*s/n)/(n-1)));}
};
struct Sampler {
 const double *x;
 int n,d,k;
 double radius;
 const double *bb;
 int nr;
 const int *period;
 const int *axis;
 mt19937 gen;
 long used=0;
 int pieces=0;
 int pilot=0;
 double visit(int idx, vec4 lo, vec4 hi, int budget) {
    int a=axis[idx];
    bool leaf=budget<128;
    int b=leaf?budget:max(16,budget/10);
    vec4 mid; for(int j=0;j<d;j++)mid[j]=.5*(lo[j]+hi[j]);
    vector<double> pts(b*d),out(b);
    vector<int> ids(b,idx);
    for(int i=0;i<b;i++)for(int j=0;j<d;j++)if(j!=a)
        pts[i*d+j]=lo[j]+generate_canonical<double,53>(gen)*(hi[j]-lo[j]);
    if(integrate(x,n,d,k,radius,bb,nr,period,pts.data(),b,ids.data(),axis,out.data()))throw 1;
    used+=b;
    if(leaf){++pieces;return accumulate(out.begin(),out.end(),0.)/b;}
    pilot+=b;
    double best=1e12,p=.5;
    int chosen=-1;
    for(int j=0;j<d;j++)if(j!=a){
        Moment moments[2];
        for(int i=0;i<b;i++)moments[pts[i*d+j]>=mid[j]].add(out[i]);
        double left=pow(max(1e-14,moments[0].sd()),2./3.);
        double right=pow(max(1e-14,moments[1].sd()),2./3.);
        if(left+right<best){chosen=j;best=left+right;p=left/best;}
    }
    int rem=budget-b;
    int left=16+int(round((rem-32)*p));
    vec4 upper=hi,lower=lo;
    upper[chosen]=lower[chosen]=mid[chosen];
    if(upper[chosen]==lo[chosen]||lower[chosen]==hi[chosen])throw 2;
    double u=visit(idx,lo,upper,left);
    double v=visit(idx,lower,hi,rem-left);
    return .5*(u+v);
 }
};
}
extern "C" int stratified(const double *x,int n,int d,int k,double radius,const double *bb,
   int nr,const int *period,const int *axis,const int *sizes,unsigned int seed,double *parts,int *stats){
   try {
     if(d!=2&&d!=4)return -1;
     Sampler s{x,n,d,k,radius,bb,nr,period,axis,mt19937(seed)};
     for(int t=0;t<nr;t++){
        vec4 lo{},hi{};
        for(int j=0;j<d;j++){lo[j]=bb[2*d*t+j];hi[j]=bb[2*d*t+d+j];}
        parts[t]=s.visit(t,lo,hi,sizes[t]);
     }
     stats[0]=s.used;stats[1]=s.pieces;stats[2]=s.pilot;return 0;
   } catch(...){return -2;}
}
