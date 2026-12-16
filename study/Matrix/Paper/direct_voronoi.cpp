// Ordered refinement of order-k Voronoi cells by successive nearest sites.
// The last selected site is farthest of the k nearest. Intersecting its
// disk with the cell gives the covered part of that cell. No discretization.
// 2D rectangles, Euclidean distances and optional periodic first coordinate.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <cstdint>
#include <limits>
using namespace std;
namespace {
using S=long double;
struct V {
    S x,y;
    V operator-(V b)const{return {x-b.x,y-b.y};}
    V operator+(V b)const{return {x+b.x,y+b.y};}
    V operator*(S t)const{return {x*t,y*t};}
};
inline S dot(V a,V b){return a.x*b.x+a.y*b.y;}
inline S det(V a,V b){return a.x*b.y-a.y*b.x;}
inline S sq(V a){return dot(a,a);}
using Poly=vector<V>;
S area(const Poly &p) {
    S v=0;
    for (size_t j=2;j<p.size();++j) v+=det(p[j-1]-p[0],p[j]-p[0]);
    return v*.5L;
}
void clip(Poly &p,Poly &work,V n,S off) {
    // Inequality dot(n,q) <= off. p is counterclockwise.
    work.clear(); V a=p.back(); S da=dot(a,n)-off;
    for(V b:p) {
        S db=dot(b,n)-off;
        if((da>0)!=(db>0)) work.push_back(a+(b-a)*(da/(da-db)));
        if(db<=0)work.push_back(b);
        a=b; da=db;
    }
    p.swap(work);
}
S edge_area(V a,V b,S rr) {
    // Signed integral for one edge of a disk-intersected polygon.
    V v=b-a; S A=sq(v); if(A<1.e-37L)return 0;
    S B=dot(a,v),C=sq(a)-rr,disc=B*B-A*C;
    array<S,4> u{}; int n=1;
    if(disc>0){
        S rt=sqrtl(disc);
        for(S w:{(-B-rt)/A,(-B+rt)/A})if(w>0&&w<1)u[n++]=w;
    }
    u[n++]=1;
    S tot=0;
    for(int j=1;j<n;++j){
        V f=a+v*u[j-1],g=a+v*u[j];
        auto z=det(f,g);
        if(sq((f+g)*.5L)<rr) tot+=z;
        else tot+=rr*atan2l(z,dot(f,g));
    }
    return tot*.5L;
}
struct Site {V c;int id;};
struct Region {
    Poly p;
    V site;
    double x0=2,y0=2,x1=-1,y1=-1;
    bool inside(V q)const{
        if(q.x<x0-1e-15L||q.x>x1+1e-15L||q.y<y0-1e-15L||q.y>y1+1e-15L)return false;
        V a=p.back();
        for(V b:p){if(det(b-a,q-a)<-1.e-21L)return false;a=b;}
        return true;
    }
};
struct Diagram {
    static constexpr int B=48;
    vector<Region> cells;
    vector<vector<int>> buckets;
    vector<Site> sites;
    vector<vector<int>> order;
    vector<char> used;
    int n,k,period;
    S rr,total=0,cov=0;
    static int bin(S x){return clamp(int(x*B),0,B-1);}
    void emit(const Poly &p,V last){
        int id=(int)cells.size();
        cells.push_back({p,last}); auto &s=cells.back();
        V a=p.back();
        total+=area(p);
        for(V v:p){
            s.x0=min(s.x0,double(v.x));s.y0=min(s.y0,double(v.y));
            s.x1=max(s.x1,double(v.x));s.y1=max(s.y1,double(v.y));
            cov+=edge_area(a-last,v-last,rr);
            a=v;
        }
        for(int i=bin(s.x0-1.e-15);i<=bin(s.x1+1.e-15);++i)
            for(int j=bin(s.y0-1.e-15);j<=bin(s.y1+1.e-15);++j)
                buckets[i*B+j].push_back(id);
    }
    void partition(const Poly &p,int remaining){
        Poly t,tmp;
        // Candidates that cannot beat an unselected competitor on any
        // vertex are pruned by clipping. Ties use row then image order.
        for(int i=0;i<(int)sites.size();++i){
            auto a=sites[i];
            if(used[a.id]) continue;
            t=p;
            for(int j:order[i]){
                auto b=sites[j];
                if(used[b.id])continue;
                V nb=b.c-a.c;
                if(nb.x==0&&nb.y==0){
                    if(j<i){t.clear();break;}
                    continue;
                }
                clip(t,tmp,nb,dot(nb,a.c+b.c)*.5L);
                if(t.size()<3)break;
            }
            if(t.size()<3||area(t)<1.e-23L)continue;
            if(remaining==1) emit(t,a.c);
            else {
                used[a.id]=1;
                partition(t,remaining-1);
                used[a.id]=0;
            }
        }
    }
    Diagram(const double*x,int N,int K,double rho,int period_,const double*box):
      buckets(B*B),used(N,0),n(N),k(K),period(period_),rr(S(rho)*rho){
        for(int i=0;i<n;++i)for(int j=-period;j<=period;++j)
            sites.push_back({{S(x[2*i])+j,x[2*i+1]},i});
        for(int i=0;i<(int)sites.size();++i) {
            auto &v=order.emplace_back();
            for(int j=0;j<(int)sites.size();++j)if(j!=i)v.push_back(j);
            stable_sort(v.begin(),v.end(),[&](int a,int b){
                return sq(sites[a].c-sites[i].c)<sq(sites[b].c-sites[i].c);
            });
        }
        partition({{box[0],box[1]},{box[2],box[1]},{box[2],box[3]},{box[0],box[3]}},k);
    }
    bool query(V q,int& fallback)const {
        for(int id:buckets[bin(q.x)*B+bin(q.y)]){
            const auto &s=cells[id];
            if(s.inside(q))return sq(q-s.site)>rr;
        }
        // Near a rounding-sensitive polygon edge, verify rows directly.
        ++fallback;
        int count=0;
        for(int i=0;i<n;++i){
            V a=q-sites[i*(1+2*period)+period].c;
            if(period)a.x-=roundl(a.x);
            if(sq(a)<=rr&&++count>=k)return false;
        }
        return true;
    }
};
}
extern "C" void *direct_build(const double*x,int n,int k,double r,int periodic,
  const double*box,double*stats){
    try {
        auto *d=new Diagram(x,n,k,r,periodic,box);
        stats[0]=d->total;
        stats[1]=d->cov;
        stats[2]=double(d->cells.size());
        return d;
    }catch(...){return nullptr;}
}
extern "C" int direct_predict(Diagram*d,const double*q,int n,uint8_t*out){
    int f=0;
    for(int i=0;i<n;++i)out[i]=uint8_t(d->query({q[i*2],q[i*2+1]},f));
    return f;
}
extern "C" void direct_free(Diagram*d){delete d;}
