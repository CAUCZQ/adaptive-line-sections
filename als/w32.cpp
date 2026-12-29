// Quantized, leaf-local sphere inequalities. Only the fit procedure reads records or IDs.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
using namespace std;
namespace {
struct Node {
    double cut; int left,axis,first,count,need; int8_t cert,pred; char pad[2];
};
struct Edge {double cut; int left,axis;}; // -1 sufficient, -2 gap, -3 local
struct Leaf {int begin,n,need,group; double inv,err,quad;};
static_assert(sizeof(Node)==32 && sizeof(Edge)==16 && sizeof(Leaf)==40);
struct Spheres {
    int d;
    const int *period;
    const double *bounds,*c,*h;
    double r2,eps;
    vector<double> buf;
    vector<int> end;
    vector<double> temp;
    void expand(const double *x,int j,double near2,double far2,double middle2) {
        if(j==d) {
            buf.push_back(middle2-r2);
            buf.insert(buf.end(),temp.begin(),temp.end());
            end.push_back(0);
            return;
        }
        for(int shift=-period[j];shift<=period[j];shift++) {
            double xj=x[j]+shift;
            double mn=max({0.,bounds[j]-xj,xj-bounds[d+j]});
            if(near2+mn*mn>r2+eps)continue;
            double dx=xj-c[j];
            temp[j]=-2*h[j]*dx;
            expand(x,j+1,near2+mn*mn,far2,middle2+dx*dx);
        }
    }
};
}
extern "C" void* flats_fit(const Node*nodes,int n,const int*ids,const double*x,int d,
    const int*period,double r,const double*bounds,int linear,Edge*tree,Leaf*leaves,
    double*coords,double*stats) {
    try {
        int row=0,merged=0;double worst=0;
        const double eps=256*numeric_limits<double>::epsilon()*(1+d)*(1+r*r);
        vector<int32_t> coef;
        vector<double> h(d);
        Spheres s;
        s.d=d;s.period=period;s.r2=r*r;s.eps=eps;s.temp.resize(d);
        for(int i=0;i<n;i++){
            const Node&p=nodes[i];
            if(p.left>=0){tree[i]={p.cut,p.left,p.axis};continue;}
            if(p.cert>=0){tree[i]={0,-1-p.cert,0};continue;}
            tree[i]={0,-3,row};
            const auto b=bounds+2*d*row;
            auto c=coords+2*d*row;
            auto& leaf=leaves[row++];
            double qmax=0;
            for(int j=0;j<d;j++){
                c[j]=.5*(b[j]+b[j+d]);
                h[j]=max(c[j]-b[j],b[j+d]-c[j]);
                c[j+d]=h[j]>0?1./h[j]:0.;
                qmax+=h[j]*h[j];
            }
            s.bounds=b;s.c=c;s.h=h.data();s.end.clear();s.buf.clear();
            int need=p.need,group=0;
            for(int k=0;k<p.count;k++){
                const double*xi=x+d*ids[p.first+k];
                double near2=0,far2=0;
                for(int j=0;j<d;j++){
                    double dx=abs(c[j]-xi[j]);
                    if(period[j])dx=min(dx,1.-dx);
                    double u=max(0.,dx-h[j]),v=period[j]?min(.5,dx+h[j]):dx+h[j];
                    near2+=u*u;far2+=v*v;
                }
                if(near2>r*r+eps)continue;
                if(far2<r*r-eps){if(--need<=0)break;continue;}
                size_t prev=s.end.size();
                s.expand(xi,0,0,0,0);
                if(s.end.size()>prev){
                    s.end.back()=1;
                    if(s.end.size()>prev+1){group=1;merged++;}
                }
            }
            if(need<=0||int(s.end.size())<need) {
                leaf={0,0,need,0,0,0,0};continue;
            }
            double size=eps;
            for(auto a:s.buf)size=max(size,abs(a));
            const double inv=2147483647./size;
            double err=0;
            if(coef.size()>size_t(numeric_limits<int>::max()))throw length_error("coefficient offset");
            leaf={int(coef.size()),int(s.end.size()),need,group,inv,0,.5*qmax};
            for(int k=0;k<leaf.n;k++){
                double total=0;
                for(int j=0;j<=d;j++){
                    double raw=s.buf[k*(d+1)+j]*inv;
                    int32_t v=int32_t(round(raw));
                    coef.push_back(v);
                    total+=abs(raw-v);
                }
                err=max(err,total);
                if(group)coef.push_back(s.end[k]);
            }
            leaf.err=err+(eps+(linear?leaf.quad:0.))*inv;
            worst=max(worst,leaf.err/inv);
        }
        stats[0]=coef.size();stats[1]=merged;stats[2]=worst;stats[3]=row;
        void* dst=malloc(max(size_t(1),coef.size()*sizeof(int32_t)));
        if(dst&&!coef.empty())memcpy(dst,coef.data(),coef.size()*sizeof(int32_t));
        return dst;
    }catch(...){return nullptr;}
}
extern "C" void flats_free(void* p){free(p);}

namespace {
template<int D,bool Cert,bool Group>
inline int local(const Leaf&l,const int32_t*f,const double*t,int d,double v) {
    if constexpr(D)d=D;
    int definite=l.need,possible=l.need;
    double best=numeric_limits<double>::infinity();
    for(int i=0;i<l.n;i++){
        double value=v+f[0];
        for(int j=0;j<d;j++)value+=t[j]*f[1+j];
        f+=d+1;
        if constexpr(Group){
            best=min(best,value);
            if(*f++==0)continue;
            value=best;best=numeric_limits<double>::infinity();
        }
        if constexpr(Cert){
            definite-=value<=-l.err;
            possible-=value<=l.err;
            if(definite<=0)return 0;
            if(possible>l.n-i-1)return 1;
        }else{
            definite-=value<=0;
            if(definite<=0)return 0;
            if(definite>l.n-i-1)return 1;
        }
    }
    if constexpr(Cert)return possible>0?1:-1;
    return 1;
}
template<int D,bool Cert>
int run(const Edge*tree,const Leaf*leaves,const double*coords,const int32_t*coef,
        const double*tight,const int8_t*sides,const double*roots,int nr,int d,
        const double*q,int n,int linear,int8_t*out) {
    if constexpr(D)d=D;
    double t[16];
    for(int i=0;i<n;i++){
        const double*y=q+d*i;
        int root=0;
        for(;root<nr;root++){
            auto b=roots+2*d*root;
            int j=0;
            for(;j<d;j++)if(y[j]<b[j]||y[j]>b[d+j])break;
            if(j==d)break;
        }
        if(root==nr)return -1;
        int k=root;
        while(tree[k].left>=0)k=tree[k].left+(y[tree[k].axis]>tree[k].cut);
        if(tree[k].left!=-3){out[i]=-tree[k].left-1;continue;}
        int r=tree[k].axis;
        if(tight){
            int off=2*d*r,hit=-1;
            for(int j=0;j<d;j++){
                if(y[j]<tight[off+j]){hit=off+j;break;}
                if(y[j]>tight[off+d+j]){hit=off+d+j;break;}
            }
            if(hit>=0){out[i]=sides[hit];continue;}
        }
        auto&l=leaves[r];
        if(l.n==0){out[i]=l.need>0;continue;}
        auto c=coords+2*d*r;
        double sq=0;
        for(int j=0;j<d;j++){
            double a=y[j]-c[j]; t[j]=a*c[j+d];sq+=a*a;
        }
        double v=(linear?l.quad:sq)*l.inv;
        auto f=coef+l.begin;
        out[i]=l.group?local<D,Cert,true>(l,f,t,d,v):local<D,Cert,false>(l,f,t,d,v);
    }
    return 0;
}
}
extern "C" int flats_query(const Edge*tree,const Leaf*leaves,const double*coords,const int32_t*coef,
        const double*tight,const int8_t*sides,const double*roots,int nr,int d,
        const double*q,int n,int linear,int cert,int8_t*out) {
#define CALL(D,C) run<D,C>(tree,leaves,coords,coef,tight,sides,roots,nr,d,q,n,linear,out)
    if(d==2)return cert?CALL(2,true):CALL(2,false);
    if(d==4)return cert?CALL(4,true):CALL(4,false);
    return cert?CALL(0,true):CALL(0,false);
#undef CALL
}
