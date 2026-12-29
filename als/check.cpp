// Post-build checker. No calls to the geometry, quantization or prediction library.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <cfenv>
#include <cstdio>
using namespace std;
namespace {
struct Node {double cut; int left,axis,first,count,need;int8_t cert,pred;char pad[2];};
struct Edge {double cut;int left,axis;};
struct Leaf {int begin,n,need,group;double scale,err,quad;};
static_assert(sizeof(Node)==32 && sizeof(Edge)==16 && sizeof(Leaf)==40 && numeric_limits<double>::is_iec559);
struct Box{double l[4],u[4];};
inline void req(bool ok,const char* text){if(!ok) throw runtime_error(text);}
inline double hi(double z){return nextafter(z,INFINITY);}
inline double lo(double z){return nextafter(z,-INFINITY);}
inline double dn(double z){return max(0.,lo(z));}
inline double sqh(double x){return hi(x*x);}
inline double sql(double x){return dn(x*x);}
inline double mul(double x,double y){return hi(x*y);}
inline double add(double x,double y){return hi(x+y);}
inline double sub(double x,double y){return hi(x-y);}
inline double divu(double x,double y){return hi(x/y);}
struct Interval{double a,b;};
inline Interval point(double x){return {x,x};}
inline Interval operator+(Interval p,Interval q){return {lo(p.a+q.a),hi(p.b+q.b)};}
inline Interval operator-(Interval p,Interval q){return {lo(p.a-q.b),hi(p.b-q.a)};}
inline Interval scale(Interval p,double t){req(t>0,"nonpositive scale");return {lo(p.a*t),hi(p.b*t)};}
inline Interval divide(Interval p,double t){req(t>0,"nonpositive divisor");return {lo(p.a/t),hi(p.b/t)};}
inline double mag(Interval p){return max(abs(p.a),abs(p.b));}
inline Interval sq(Interval p){return {p.a*p.b<=0?0.:min(sql(p.a),sql(p.b)),sqh(mag(p))};}
inline Interval midpointdist(double x, double y,bool circ){
    double t=abs(x-y);double a=dn(t),b=hi(t);
    if(!circ)return {a,b};
    return {min(a,dn(1-b)),min(b,hi(1-a))};
}
struct Dist {double l[4],u[4];double mn=0,mx=0;};
struct Env{double m,e;}; // absolute bound on ideal magnitude and on propagation error
inline double rnd(double x){return add(mul(x,0x1p-53),numeric_limits<double>::denorm_min());}
inline Env plusR(Env a,Env b){
    double m=add(a.m,b.m),e=add(a.e,b.e);return{m,add(e,rnd(add(m,e)))};
}
inline Env prodR(Env a,Env b){
    double m=mul(a.m,b.m),e=add(add(mul(a.e,b.m),mul(a.m,b.e)),mul(a.e,b.e));return{m,add(e,rnd(add(m,e)))};
}
const double piUp=3.141592653589794;
struct Check{
 const double *x,*roots,*coords,*tight;const int *period,*ids;
 const Node*nodes; const Edge*tree;const Leaf*leaves; const int32_t*coef;const int8_t*sides;
 int n,d,k,nr,nn,nl,ni,ncoef;
 double rho,rlo,rhi,vl=0,vh=0,gl=0,gh=0,w=0,emax=0,local=0,eta=0,minSlack=INFINITY;
 long long extra=0,tests=0,blocks=0,slabs=0,copies=0,omitted=0,preserved=0,expanded=0,active=0,groups=0,visits=0;
 vector<bool> seen,used;
 Interval volume(const Box& b){
   double l=1,u=1;
   for(int j=0;j<d;j++){req(b.l[j]<b.u[j],"nonpositive side");double a=b.u[j]-b.l[j];l=dn(l*dn(a));u=mul(u,hi(a));}
   return {l,u};
 }
 Dist dist(const Box& b, const double *z){
   Dist h;
   for(int j=0;j<d;j++){
     double c=(b.l[j]+b.u[j])*.5,hw=hi(max(c-b.l[j],b.u[j]-c));
     Interval dd=midpointdist(c,z[j],period[j]);
     h.l[j]=dn(dd.a-hw);h.u[j]=add(dd.b,hw);
     if(period[j])h.u[j]=min(.5,h.u[j]);
     h.mn=dn(h.mn+sql(h.l[j]));h.mx=add(h.mx,sqh(h.u[j]));
   }
   return h;
 }
 bool prove(const Box&b, int label,int axis,int depth=0){
   req(label==0||label==1,"invalid label");int sure=0,possible=0;
   ++tests;
   for(int i=0;i<n;i++){
     Dist s=dist(b,x+i*d);sure+=s.mx<=rlo;possible+=s.mn<=rhi;
     if(sure>=k)return label==0;
   }
   if(possible<k)return label==1;
   if(axis<0||depth>=54||extra>=1000000)return false;
   double mid=(b.l[axis]+b.u[axis])*.5;if(mid<=b.l[axis]||mid>=b.u[axis])return false;
   ++extra;Box l=b,h=b;l.u[axis]=h.l[axis]=mid;
   return prove(l,label,axis,depth+1)&&prove(h,label,axis,depth+1);
 }
 void verified(const Box& b,int label,int axis){
   req(prove(b,label,axis),axis<0?"unverified terminal label":"unverified clipped slab");
   if(axis<0)blocks++;else slabs++;
   if(label){auto v=volume(b);gl=dn(gl+v.a);gh=add(gh,v.b);}
 }
 double shell(double e){
   double sum=max(mul(2.,rhi),add(rhi,e)),width=min(mul(2.,e),add(rhi,e));
   return d==2?mul(piUp,width):mul(mul(.5,sqh(piUp)),mul(width,sum));
 }
 double localized(const Box&b,const Dist& v,double e){
   double p[4],cap[4];
   for(int j=0;j<d;j++){
     int m=(v.l[j]<=0 || (period[j]&&v.u[j]>=.5))?2:1;
     double s=lo(rlo-e),t=hi(rhi+e);
     for(int a=0;a<d;a++)if(a!=j){s=lo(s-sqh(v.u[a]));t=hi(t-sql(v.l[a]));}
     if(t<0)return 0;
     double l=max(v.l[j],dn(sqrt(max(0.,s)))),h=min(v.u[j],hi(sqrt(t)));
     if(l>h)return 0;
     p[j]=min(hi(b.u[j]-b.l[j]),mul(m,hi(h-l)));
     double denom=dn(dn(sqrt(dn(sql(l)+dn(2.*e))))+l);
     cap[j]=denom>0?min(p[j],divu(mul(2.*m,e),denom)):p[j];
   }
   double z=shell(e);
   for(int j=0;j<d;j++){double q=cap[j];for(int a=0;a<d;a++)if(a!=j)q=mul(q,p[a]);z=min(z,q);}
   return z;
 }
 // Bound physical score deviation using the *stored* inverse lengths, integer words and scale.
 double score(const Box& b, const double* c, const double* z, const int* shift, const int32_t* code, double S){
   Interval constant={-rhi,-rlo};double drift=0;
   Env square={0,0},linear[4];
   for(int j=0;j<d;j++){
     req(isfinite(c[j])&&isfinite(c[j+d])&&c[j+d]>0,"bad leaf coordinates");
     double M=hi(max(abs(b.l[j]-c[j]),abs(b.u[j]-c[j])));
     Interval dz=point(c[j])-(point(z[j])+point(shift[j]));
     constant=constant+sq(dz);
     Interval diff=scale(divide(point(code[j+1]),S),c[j+d])-scale(dz,2);
     drift=add(drift,mul(mag(diff),M));
     const double init=rnd(1.); Env diffQ={M,add(init,rnd(add(M,init)))};square=plusR(square,prodR(diffQ,diffQ));
     linear[j]=prodR(prodR(diffQ,{c[j+d],0}),{abs(double(code[1+j])),0});
   }
   drift=add(drift,mag(divide(point(code[0]),S)-constant));
   Env y=plusR(prodR(square,{S,0}),{abs(double(code[0])),0});
   for(int j=0;j<d;j++)y=plusR(y,linear[j]);
   req(add(y.m,y.e)<1e150&&isfinite(drift),"overflow risk");
   double extraErr=divu(y.e,S);
   eta=max(eta,extraErr);
   return add(drift,extraErr);
 }
 void core(const Box& b,const Node&p,int row){
   if(ncoef==-1){w=add(w,volume(b).b);return;}
   const Leaf& l=leaves[row];
   const auto c=coords+row*2*d;
   auto vol=volume(b);w=add(w,vol.b);
   if(!l.n){req(prove(b,l.need>0,-1),"unverified constant core");return;}
   ++active;
   req(l.n>0&&l.need>0&&l.scale>0&&isfinite(l.scale)&&l.err>=0&&isfinite(l.err),"invalid local score");
   int pos=l.begin,stride=d+1+(l.group!=0);
   req(l.begin>=0&&l.begin+(long long)stride*l.n<=ncoef,"bad coefficient span");
   req(p.first>=0&&p.count>=0&&p.first+(long long)p.count<=ni,"bad candidate span");
   int pool=0,need=k;
   double hist=hi(l.err/l.scale),E=0;
   vector<Dist> candidates;
   const double eps=256*numeric_limits<double>::epsilon()*(1+d)*(1+rho*rho);
   for(int i=0;i<n;i++){
     const auto z=x+d*i;Dist all=dist(b,z);++visits;
     if(pool==p.count||ids[p.first+pool]!=i){
        if(all.mx<=rlo)need--;
        else req(all.mn>rhi,"missing record");
        continue;
     }
     ++pool;candidates.push_back(all);
     // Decode the record-to-score witness from the candidate and copy ordering.
     // No decision based on the floating-point witness is accepted unchecked.
     double near=0,far=0;
     for(int j=0;j<d;j++){
       double dx=abs(c[j]-z[j]),half=max(c[j]-b.l[j],b.u[j]-c[j]);
       if(period[j])dx=min(dx,1.-dx);
       double a=max(0.,dx-half),u=period[j]?min(.5,dx+half):dx+half;
       near+=a*a;far+=u*u;
     }
     if(near>rho*rho+eps){req(all.mn>rhi,"bad culled record");continue;}
     if(far<rho*rho-eps){req(all.mx<=rlo,"bad constant record");need--;continue;}
     int shifts[4]={},m=0;
     auto emit=[&](auto&&self,int j,double near2,double lb)->void{
       if(j<d){
         for(int h=-period[j];h<=period[j];h++){
           shifts[j]=h;double u=z[j]+h;
           double dx=max({0.,b.l[j]-u,u-b.u[j]});
           double ldx=max({0.,lo(b.l[j]-hi(u)),lo(lo(u)-b.u[j])});
           self(self,j+1,near2+dx*dx,dn(lb+sql(ldx)));
         }
         return;
       }
       if(near2>rho*rho+eps){req(lb>rhi,"unverified omitted copy");omitted++;return;}
       req(pos+stride<=l.begin+l.n*stride,"omitted score");
       if(l.group&&m>0)req(coef[pos-1]==0,"copy group split");
       E=max(E,score(b,c,z,shifts,coef+pos,l.scale));pos+=stride;copies++;m++;
     };
     emit(emit,0,0.,0.);
     if(!m){req(all.mn>rhi,"omitted all copies");continue;}
     if(l.group)req(coef[pos-1]==1,"bad group delimiter");
     if(m>1){req(l.group!=0,"multiple copies not grouped");groups++;}
   }
   req(pool==p.count&&need==l.need&&pos==l.begin+stride*l.n,"contribution mismatch");
   minSlack=min(minSlack,lo(lo(l.err/l.scale)-E));
   if(E>lo(l.err/l.scale))expanded++;else preserved++;
   E=max(E,hist);emax=max(emax,E);
   double loc=0;for(auto &v:candidates)loc=add(loc,localized(b,v,E));
   local=add(local,min(vol.b,loc));
 }
 void traverse(Box b,int i){
   req(i>=0&&i<nn&&!seen[i],"invalid tree topology");seen[i]=true;
   auto p=nodes[i];auto e=tree[i];
   if(e.left>=0){
     req(e.axis>=0&&e.axis<d&&e.cut>b.l[e.axis]&&e.cut<b.u[e.axis]&&e.left+1<nn,"invalid split");
     Box a=b;a.u[e.axis]=b.l[e.axis]=e.cut;traverse(a,e.left);traverse(b,e.left+1);return;
   }
   if(e.left==-1||e.left==-2){verified(b,-1-e.left,-1);return;}
   req(e.left==-3&&e.axis>=0&&e.axis<nl&&!used[e.axis],"invalid leaf");int row=e.axis;used[row]=true;
   if(tight){
     auto t=tight+row*2*d;auto lab=sides+row*2*d;
     for(int j=0;j<d;j++){
       req(t[j]>=b.l[j]&&t[j+d]<=b.u[j]&&t[j]<t[j+d],"bad slab cut");
       if(t[j]>b.l[j]){Box a=b;a.u[j]=t[j];verified(a,lab[j],j);b.l[j]=t[j];}
       if(t[j+d]<b.u[j]){Box a=b;a.l[j]=t[j+d];verified(a,lab[j+d],j);b.u[j]=t[j+d];}
     }
   }
   core(b,p,row);
 }
 void run(double*out){
   req((d==2||d==4)&&n>0&&k>0&&rho>0&&rho<1&&fegetround()==FE_TONEAREST,"unsupported case");
   seen.resize(nn);used.resize(nl);
   rlo=sql(rho);rhi=sqh(rho);
   for(int i=0;i<nr;i++){
     Box b={};for(int j=0;j<d;j++){b.l[j]=roots[i*2*d+j];b.u[j]=roots[i*2*d+d+j];}
     auto v=volume(b);vl=dn(vl+v.a);vh=add(vh,v.b);traverse(b,i);
   }
   req(vl>0&&all_of(seen.begin(),seen.end(),[](bool b){return b;})&&all_of(used.begin(),used.end(),[](bool b){return b;}),"missing terminal");
   double L=dn(gl/vh),U=min(1.,divu(add(gh,w),vl)),W=min(1.,divu(w,vl));
   double G=emax?divu(mul(n,shell(emax)),vl):0,D=divu(local,vl);
   double delta=min({W,G,D}),margin=lo(L-mul(99,delta)),iou=delta>0?dn(L/add(L,delta)):1;
   int j=0;
   for(double a:{L,U,W,G,D,delta,margin,iou,emax,eta,minSlack,(double)blocks,(double)slabs,(double)tests,(double)extra,(double)active,(double)copies,(double)groups,(double)omitted,(double)expanded,(double)visits,vl,vh})out[j++]=a;
 }
};
}
extern "C" int audit(int n,int d,int k,int nr,int nn,int nl,int ni,int ncoef,double r,
 const double*x,const double*roots,const int*period,const Node*nodes,const int*ids,const Edge*tree,const Leaf*leaves,const double*coords,const int32_t*coef,const double*tight,const int8_t*sides,double*out){
 try{
   Check t{};t.n=n;t.d=d;t.k=k;t.nr=nr;t.nn=nn;t.nl=nl;t.ni=ni;t.ncoef=ncoef;t.rho=r;t.x=x;t.roots=roots;t.period=period;t.nodes=nodes;t.ids=ids;t.tree=tree;t.leaves=leaves;t.coords=coords;t.coef=coef;t.tight=tight;t.sides=sides;t.run(out);return 0;
 }catch(const exception& e){fprintf(stderr,"check failed: %s\n",e.what());return 1;}
}
