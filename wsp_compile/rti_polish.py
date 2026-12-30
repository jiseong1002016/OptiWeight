def correction(limit):
    if type(limit) is not int or limit<0:
        raise ValueError('Active-set limit must be a nonnegative integer')
    if not limit:
        return ''
    return """
    std::array<int,H> face{};
    for(int t=0;t<H;++t) {
        const double* bounds=input+t*stride+K+N+1;
        face[t]=bounds[0]==bounds[1]?2:delta[t]==bounds[0]?-1:delta[t]==bounds[1]?1:0;
    }
    bool accepted=false;
    for(int pass=0;pass<LIMIT;++pass) {
        Gram P{};
        State v{};
        std::array<State,H> gain{},state{};
        Stages bias{},candidate{};
        for(int t=H-1;t>=0;--t) {
            const double* p=input+t*stride+K;
            Gram qa{},prior{};
            State qb{},linear{};
            for(int i=0;i<N;++i) for(int j=0;j<N;++j) {
                const double w=terminal_enabled && t==H-1?terminal_cost[i][j]:(i==j?W[i]:0.);
                P[i][j]+=w;
                v[i]+=w*p[j];
                qb[i]+=P[i][j]*a[t][j][N];
                for(int k=0;k<N;++k) qa[i][k]+=P[i][j]*a[t][j][k];
            }
            if(face[t]) bias[t]=delta[t];
            else {
                double pivot=R,rhs=R*p[N];
                for(int i=0;i<N;++i) {
                    pivot+=a[t][i][N]*qb[i];
                    rhs+=a[t][i][N]*v[i];
                    for(int j=0;j<N;++j) gain[t][j]-=a[t][i][N]*qa[i][j];
                }
                if(!(pivot>0.) || !std::isfinite(pivot)) return false;
                bias[t]=-rhs/pivot;
                for(auto& g:gain[t]) g/=pivot;
            }
            for(int i=0;i<N;++i) for(int j=0;j<N;++j) {
                linear[i]+=a[t][j][i]*(v[j]+qb[j]*bias[t]);
                for(int k=0;k<N;++k) prior[i][k]+=a[t][j][i]*(qa[j][k]+qb[j]*gain[t][k]);
            }
            P=prior;
            v=linear;
        }
        State x{};
        double fraction=1.;
        int hit=-1,side=0;
        for(int t=0;t<H;++t) {
            const double* bounds=input+t*stride+K+N+1;
            double u=bias[t];
            for(int i=0;i<N;++i) u+=gain[t][i]*x[i];
            if(!std::isfinite(u)) return false;
            candidate[t]=u;
            if(u<bounds[0] || u>bounds[1]) {
                const double step_to_face=(std::clamp(u,bounds[0],bounds[1])-delta[t])/(u-delta[t]);
                if(!std::isfinite(step_to_face)) return false;
                if(hit<0 || step_to_face<fraction) {
                    fraction=step_to_face;
                    hit=t;
                    side=u<bounds[0]?-1:1;
                }
            }
            for(int i=0;i<N;++i) {
                state[t][i]=a[t][i][N]*u;
                for(int j=0;j<N;++j) state[t][i]+=a[t][i][j]*x[j];
                if(!std::isfinite(state[t][i])) return false;
            }
            x=state[t];
        }
        if(hit>=0) {
            for(int t=0;t<H;++t) {
                const double* bounds=input+t*stride+K+N+1;
                const double u=delta[t]+fraction*(candidate[t]-delta[t]);
                if(!std::isfinite(u)) return false;
                delta[t]=std::clamp(u,bounds[0],bounds[1]);
            }
            delta[hit]=input[hit*stride+K+N+(side<0?1:2)];
            face[hit]=side;
            continue;
        }
        delta=candidate;
        State adjoint{};
        int release=-1;
        double worst=1.e-10;
        for(int t=H-1;t>=0;--t) {
            const double* p=input+t*stride+K;
            double grad=R*(p[N]+delta[t]);
            State prev{};
            for(int i=0;i<N;++i) {
                if(terminal_enabled && t==H-1) {
                    for(int j=0;j<N;++j) adjoint[i]+=terminal_cost[i][j]*(p[j]+state[t][j]);
                } else adjoint[i]+=W[i]*(p[i]+state[t][i]);
                grad+=a[t][i][N]*adjoint[i];
                for(int j=0;j<N;++j) prev[j]+=a[t][i][j]*adjoint[i];
            }
            adjoint=prev;
            if(!std::isfinite(grad) || (!face[t] && std::abs(grad)>1.e-10)) return false;
            if(face[t]!=2 && face[t]*grad>worst) {
                worst=face[t]*grad;
                release=t;
            }
        }
        if(release<0) {
            accepted=true;
            break;
        }
        face[release]=0;
    }
    if(!accepted) return false;
""".replace('LIMIT',str(limit))
