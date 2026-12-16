// Direct comparators, independent of the adaptive section tree. C++17.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <utility>
#include <numeric>
#include <cstdint>
using namespace std;

namespace {
using V=vector<double>;
using I=vector<int>;
using B=int8_t;
struct Root {
    V a,b,h,ih; I shape; int base; double dv;
    size_t bytes()const{return sizeof(Root)+a.size()*(4*sizeof(double)+sizeof(int));}
};
struct Cell {
    int start=0,stop=0,need=0;
    B sure=-1,label=0;
};
struct Idx {
    int d,k; double r2;
    vector<Root> boxes;
    I circ,ids,unsure;
    V x,cdf;
    vector<Cell> cells;
    int n;
    Idx(const double* X,int N,int D,int K,double rho,const double* bb,
        int nr,const int* period,const int* shp,double* out):
        d(D),k(K),r2(rho*rho),circ(period,period+d),x(X,X+N*d),n(N) {
        double total=0.,lo=0.,w=0.,g=0.;
        double eps=64*numeric_limits<double>::epsilon()*max(1.+r2,double(d));
        size_t maxlist=0;
        for(int t=0;t<nr;t++,bb+=2*d,shp+=d) {
            Root z;
            z.a.assign(bb,bb+d);z.b.assign(bb+d,bb+2*d);
            z.shape.assign(shp,shp+d); z.base=int(cells.size());
            z.dv=1.; int nc=1;
            for(int j=0;j<d;j++){
                double h=(z.b[j]-z.a[j])/shp[j];
                z.h.push_back(h); z.ih.push_back(1./h);
                z.dv*=h; nc*=shp[j];
            }
            cells.resize(z.base+nc);
            vector<I> partial(nc); I sure(nc),mid(nc);
            struct Entry {int i;double lb,ub,c;};
            vector<vector<Entry>> ranges(d);
            for(int i=0;i<n;i++){
                bool impossible=false;
                for(int j=0;j<d;j++){
                    auto& o=ranges[j]; o.clear();
                    double y=x[i*d+j],h=z.h[j];
                    for(int l=0;l<shp[j];l++){
                        double dist=abs(y-(z.a[j]+(l+.5)*h));
                        if(circ[j])dist=min(dist,1-dist);
                        double u=max(0.,dist-.5*h);if(u*u>r2+eps)continue;
                        double v=dist+.5*h;if(circ[j])v=min(v,.5);
                        o.push_back({l,u*u,v*v,dist*dist});
                    }
                    if(o.empty()){impossible=true;break;}
                }
                if(impossible) continue;
                auto visit=[&](auto&& f,int j,int prev,double mn,double mx,double ctr)->void{
                    int base=prev*shp[j];
                    for(const Entry& a:ranges[j]){
                        if(mn+a.lb>r2+eps)continue;
                        int loc=base+a.i;
                        if(j+1<d)f(f,j+1,loc,mn+a.lb,mx+a.ub,ctr+a.c);
                        else if(sure[loc]<k){
                            if(mx+a.ub<=r2-eps)sure[loc]++;
                            else partial[loc].push_back(i);
                            if(ctr+a.c<=r2)mid[loc]++;
                        }
                    }
                };
                visit(visit,0,0,0.,0.,0.);
            }
            for(int loc=0;loc<nc;loc++){
                Cell& c=cells[z.base+loc];
                c.need=k-sure[loc]; c.label=mid[loc]<k;
                int candidates=int(partial[loc].size());
                if(c.need<=0){c.sure=0;c.label=0;}
                else if(c.need>candidates){c.sure=1;c.label=1;lo+=z.dv;}
                else{
                    c.start=int(ids.size());ids.insert(ids.end(),partial[loc].begin(),partial[loc].end());
                    c.stop=int(ids.size());w+=z.dv;cdf.push_back(w);unsure.push_back(z.base+loc);
                    maxlist=max(maxlist,partial[loc].size());
                }
                g+=c.label*z.dv;total+=z.dv;
            }
            boxes.push_back(move(z));
        }
        size_t sz=sizeof(Idx)+cells.capacity()*sizeof(Cell)+
            (x.capacity()+cdf.capacity())*sizeof(double)+
            (circ.capacity()+ids.capacity()+unsure.capacity())*sizeof(int);
        for(auto &z:boxes)sz+=z.bytes();
        out[0]=lo/total;out[1]=(lo+w)/total;out[2]=g/total;out[3]=sz;
        out[4]=cells.size();out[5]=unsure.size();out[6]=ids.size();out[7]=maxlist;
    }
    template<int D> B eval(const double* q,int mode) const {
        int len=D?D:d;
        for(const Root& z:boxes){
            int id=0;
            int j=0;
            for(;j<len;j++){
                if(!(q[j]>=z.a[j]&&q[j]<=z.b[j]))break;
                id=id*z.shape[j]+min(z.shape[j]-1,int((q[j]-z.a[j])*z.ih[j]));
            }
            if(j!=len)continue;
            const Cell& c=cells[z.base+id];
            if(mode==0)return c.label;
            if(mode==1||c.sure>=0)return c.sure;
            int need=c.need;
            for(int u=c.start;u<c.stop;u++){
                const double* p=x.data()+ids[u]*len;
                double l2=0.;
                for(int v=0;v<len;v++){
                    double a=abs(q[v]-p[v]);
                    if(circ[v])a=min(a,1-a);
                    l2+=a*a;
                }
                if(l2<=r2&&--need==0)return 0;
                if(c.stop-u-1<need)break;
            }
            return 1;
        }
        return -2;
    }
    void draw(const double* u,double* p) const {
        auto it=upper_bound(cdf.begin(),cdf.end(),u[0]*cdf.back());
        int id=unsure[min(size_t(it-cdf.begin()),cdf.size()-1)];
        int t=0;
        while(t+1<int(boxes.size())&&id>=boxes[t+1].base)t++;
        const Root& z=boxes[t];id-=z.base;
        for(int j=d-1;j>=0;j--){
            int i=id%z.shape[j];id/=z.shape[j];
            // Keep user-supplied points on digital grid boundaries inside the selected cell.
            p[j]=z.a[j]+(i+u[j+1])*z.h[j];
            double a=(p[j]-z.a[j])*z.ih[j];
            if(a<i||a>=i+1||u[j+1]==0.)
                p[j]=z.a[j]+(i+(a>=i+1?1.-1.e-8:1.e-8))*z.h[j];
        }
    }
};
}
extern "C" void* make_grid(const double* x,int n,int d,int k,double rho,const double* bb,
        int nr,const int* period,const int* shape,double* out){
    try{return new Idx(x,n,d,k,rho,bb,nr,period,shape,out);}catch(...){return nullptr;}
}
extern "C" void release_grid(Idx* a){delete a;}
extern "C" void read_grid(const Idx* a,const double* q,int count,int mode,B* result){
    for(int i=0;i<count;i++,q+=a->d)
        result[i]=a->d==2?a->eval<2>(q,mode):a->d==4?a->eval<4>(q,mode):a->eval<0>(q,mode);
}
extern "C" void sample_grid(const Idx* a,const double* u,int count,double* result){
    for(int i=0;i<count;i++,u+=a->d+1,result+=a->d)a->draw(u,result);
}
extern "C" int integrate(const double* x,int n,int d,int k,double rho,const double* bb,
        int nr,const int* period,const double* q,int count,const int* roots,const int* axes,double* out){
    try{
        vector<pair<double,int>> events; events.reserve(4*n);
        for(int i=0;i<count;i++,q+=d){
            int t=roots[i],a=axes[t];
            const double* b=bb+2*d*t;double lo=b[a],hi=b[a+d];events.clear();
            for(int l=0;l<n;l++){
                const double* y=x+l*d;double sum=0.;
                for(int j=0;j<d;j++)if(j!=a){
                    double z=abs(q[j]-y[j]); if(period[j])z=min(z,1.-z);
                    sum+=z*z;
                }
                if(sum>=rho*rho)continue; // singletons have zero length
                double h=sqrt(rho*rho-sum);
                auto add=[&](double left,double right){
                    left=max(lo,left);right=min(hi,right);
                    if(right>left){events.emplace_back(left,1);events.emplace_back(right,-1);}
                };
                if(period[a]&&h>=.5)add(lo,hi);
                else for(int r=-period[a];r<=period[a];r++)add(y[a]+r-h,y[a]+r+h);
            }
            sort(events.begin(),events.end());double last=lo,g=0.;int num=0;
            for(const auto& e:events){
                if(num<k)g+=e.first-last;
                last=e.first;num+=e.second;
            }
            if(num<k)g+=hi-last;
            out[i]=g/(hi-lo);
        }
        return 0;
    }catch(...){return -1;}
}
