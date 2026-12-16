// Independent planar competitor. Integrate x dy along the boundary of a
// k-covered rectangle. Circle intersections change the depth by multiplicity.
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>
using namespace std;
struct Disk{double x,y; int mult;};
using Event=pair<double,int>;
static const double pi=acos(-1.), tau=2*pi;
static inline double wrap(double a){
    if(a<0)a+=tau;
    if(a>=tau)a-=tau;
    return a;
}
static double clipped(const double* points, int n, int k, double r,
                      const double* rect, int cyl, long long* stats){
    const double a=rect[0],b=rect[1],c=rect[2],d=rect[3];
    vector<pair<double,double>> support;
    for(int i=0;i<n;i++)
        for(int l=-cyl;l<=cyl;l++){
            double x=points[2*i]+l, y=points[2*i+1];
            if(x+r>a && x-r<c && y+r>b && y-r<d)support.emplace_back(x,y);
        }
    sort(support.begin(),support.end());
    vector<Disk> z;
    for(auto [x,y]:support){
        if(z.empty()||z.back().x!=x||z.back().y!=y)z.push_back({x,y,1});
        else z.back().mult++;
    }
    stats[0]+=z.size();
    vector<Event> e;
    e.reserve(2*z.size()+10);
    // Use Green's theorem with the translated abscissa (x-a).
    // The only nonzero edge contribution comes from the right side.
    long double area=0;
    for(auto s:z){
        const double dist=c-s.x;
        if(abs(dist)>=r)continue;
        const double h=sqrt(r*r-dist*dist);
        double u=max(b,s.y-h),v=min(d,s.y+h);
        if(u<v){
            e.emplace_back(u,s.mult);
            e.emplace_back(v,-s.mult);
        }
    }
    sort(e.begin(),e.end());
    int depth=0;double last=b;
    for(auto [end,step]:e){
        if(depth>=k)area+=(c-a)*(end-last);
        depth+=step;
        last=end;
    }
    for(int i=0;i<int(z.size());i++){
        Disk s=z[i];e.clear();
        e.emplace_back(tau,0);
        depth=0;
        auto wall=[&](double t,double shift){
            if(abs(t)>=1)return;
            double alpha=acos(t);
            e.emplace_back(wrap(shift-alpha),0);
            e.emplace_back(wrap(shift+alpha),0);
        };
        wall((a-s.x)/r,0);wall((c-s.x)/r,0);
        wall((b-s.y)/r,pi/2);wall((d-s.y)/r,pi/2);
        for(int j=0;j<int(z.size());j++)if(i!=j){
            double dx=z[j].x-s.x,dy=z[j].y-s.y,L=dx*dx+dy*dy;
            if(L>=4*r*r)continue;
            double phi=atan2(dy,dx),alpha=acos(min(1.,sqrt(L)/(2*r)));
            double lo=wrap(phi-alpha),hi=wrap(phi+alpha);
            if(lo>hi)depth+=z[j].mult;
            e.emplace_back(lo,z[j].mult);
            e.emplace_back(hi,-z[j].mult);
        }
        sort(e.begin(),e.end());
        stats[1]+=e.size();
        double lo=0;
        for(auto [hi,step]:e){
            if(hi>lo && depth<k && depth+s.mult>=k){
                double t=(hi+lo)*.5,x=s.x+r*cos(t),y=s.y+r*sin(t);
                if(x>=a&&x<=c&&y>=b&&y<=d){
                    area+=(s.x-a)*r*(sin(hi)-sin(lo))
                        +.5*r*r*((hi-lo)+.5*(sin(2*hi)-sin(2*lo)));
                    stats[2]++;
                }
            }
            depth+=step;lo=hi;
        }
    }
    return double(area);
}
extern "C" double arcs(const double* p,int n,int k,double r,
                       const double* boxes,int m,int cyl,long long* stats){
    if(k>n||r==0)return 1.;
    double covered=0,vol=0;
    for(int i=0;i<m;i++){
        auto h=boxes+4*i;
        covered+=clipped(p,n,k,r,h,cyl,stats);
        vol+=(h[2]-h[0])*(h[3]-h[1]);
    }
    return 1-covered/vol;
}
