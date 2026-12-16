// Independent area referee. Each non-periodic integration axis becomes the
// last coordinate. Periodic transverse coordinates use the shortest displacement.
#include <algorithm>
#include <cmath>
#include <vector>
using std::vector;
template<int D, bool Cyclic>
double integrate(const double* z, int n, const double* q, int N, int k,
                 double rho, double a, double b) {
    vector<double> begin(n),end(n);
    double sum=0.,rho2=rho*rho;
    for(int s=0;s<N;s++,q+=D-1){
        int always=0, count=0;
        const double *x=z;
        for(int i=0;i<n;i++,x+=D){
            double r2=rho2;
            for(int j=0;j<D-1;j++){
                double d=std::abs(x[j]-q[j]);
                if(Cyclic && j==0) d=std::min(d,1.-d);
                r2-=d*d;
            }
            if(r2<=0.) continue;  // one tangent has zero length
            const double h=std::sqrt(r2),l=std::max(a,x[D-1]-h),r=std::min(b,x[D-1]+h);
            if(l>=r)continue;
            if(l<=a && r>=b){ if(++always>=k)break; continue; }
            begin[count]=l;end[count]=r;++count;
        }
        const int needed=k-always;
        if(needed<=0)continue;
        if(count<needed){sum+=b-a;continue;}
        // Merge two sorted endpoint lists. Closed vs open endpoints do not affect length.
        std::sort(begin.begin(),begin.begin()+count);
        std::sort(end.begin(),end.begin()+count);
        int L=0,R=0;
        double prev=a,missing=0;
        while(L<count){
            if(L-R<needed){
                // Skip all starts up to the next candidate entry. At that position
                // account for every interval that has already expired.
                L=needed+R;
                if(L>count)break;
                const double t=begin[L-1];
                while(R<L && end[R]<=t)R++;
                if(L-R<needed)continue;
                missing+=t-prev;
            }
            // Until the (L-needed+1)-st end, at least 'needed' intervals cover.
            R=L-needed+1;prev=end[R-1];
            while(L<count && begin[L]<=prev)L++;
            if(L==count && L-R>=needed){prev=end[count-needed];break;}
        }
        sum+=missing+(b-prev);
    }
    return sum/(N*(b-a));
}
extern "C" double evaluate(const double* z,int n,const double* q,int N,int k,
                            double r,double a,double b,int dim,int cyc){
    if(dim==4 && !cyc)return integrate<4,false>(z,n,q,N,k,r,a,b);
    if(dim==2 && !cyc)return integrate<2,false>(z,n,q,N,k,r,a,b);
    if(dim==2 && cyc)return integrate<2,true>(z,n,q,N,k,r,a,b);
    return NAN;
}

// Independent area check in a 2-D rectangle. Integrate (x-left)dy on the boundary
// of the >=k-fold union, with positive orientation. The only straight segment
// that contributes lies on the right edge; each circle contributes on arcs
// where adding its multiplicity crosses k. Periodic images require rho < 1/2.
#include <utility>
struct Disk{long double x,y;int mult;};
extern "C" double green(const double *records,int n,int k,double radius,
                        const double *bounds,int cyc) {
    const long double L=bounds[0], B=bounds[1], R=bounds[2], T=bounds[3];
    const long double r=radius, r2=r*r, pi=acosl(-1.L),period=2*pi;
    if(k<=0 || r<0 || (cyc && r>=.5L))return NAN;
    if(r==0 || k>n)return 1;
    vector<Disk> disks;
    for(int i=0;i<n;i++)for(int shift=-cyc;shift<=cyc;shift++){
        long double x=records[2*i]+(long double)shift,y=records[2*i+1];
        if(x+r<=L || x-r>=R || y+r<=B || y-r>=T)continue;
        bool repeated=false;
        for(auto& p:disks)if(x==p.x && y==p.y){++p.mult;repeated=true;break;}
        if(!repeated)disks.push_back({x,y,1});
    }
    long double area=0;
    vector<std::pair<long double,int>> edge;
    for(auto &a:disks){
        long double s=r2-(R-a.x)*(R-a.x);
        if(s<=0)continue;
        long double y0=std::max(B,a.y-sqrtl(s)),y1=std::min(T,a.y+sqrtl(s));
        if(y0<y1){edge.push_back({y0,a.mult});edge.push_back({y1,-a.mult});}
    }
    std::sort(edge.begin(),edge.end());
    int cover=0;long double yprev=B;
    for(auto [y,delta]:edge){
        if(cover>=k)area+=(y-yprev)*(R-L);
        cover+=delta;yprev=y;
    }
    for(auto &a:disks){
        vector<long double> angles{0,period};
        auto cut=[&](long double t){
            if(t<0)t+=period;
            if(t>period)t-=period;
            angles.push_back(t);
        };
        for(auto x:{L,R})if(fabsl(x-a.x)<r){
            auto t=acosl((x-a.x)/r);cut(t);cut(-t);
        }
        for(auto y:{B,T})if(fabsl(y-a.y)<r){
            auto t=asinl((y-a.y)/r);cut(t);cut(pi-t);
        }
        vector<Disk> neighbors;
        for(auto &b:disks)if(&a!=&b){
            auto dx=b.x-a.x,dy=b.y-a.y,q=dx*dx+dy*dy;
            if(q>=4*r2)continue;
            auto t=atan2l(dy,dx),u=acosl(std::min(1.L,sqrtl(q)/(2*r)));
            cut(t-u);cut(t+u);neighbors.push_back(b);
        }
        std::sort(angles.begin(),angles.end());
        for(size_t i=1;i<angles.size();i++){
            auto l=angles[i-1],h=angles[i],t=(l+h)/2;
            if(l>=h)continue;
            auto x=a.x+r*cosl(t),y=a.y+r*sinl(t);
            if(x<L||x>R||y<B||y>T)continue;
            int c=0;
            for(auto &b:neighbors){
                auto dx=x-b.x,dy=y-b.y;
                if(dx*dx+dy*dy<r2)c+=b.mult;
                if(c>=k)break;
            }
            if(c<k && c+a.mult>=k)
              area+=(a.x-L)*r*(sinl(h)-sinl(l))+r2*((h-l)/2+(sinl(2*h)-sinl(2*l))/4);
        }
    }
    return double(1-area/((R-L)*(T-B)));
}
