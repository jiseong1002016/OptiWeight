from dataclasses import dataclass

import numpy as np

from .rti_polish import correction


@dataclass(frozen=True)
class ScalarRTI:
    horizon: int
    weights: tuple
    effort: float
    loops: int
    entries: tuple

    def pack(self, jac, path, plan, low, high):
        h,n = self.horizon,len(self.weights)
        if any(np.iscomplexobj(v) for v in (jac,path,plan,low,high)):
            raise ValueError('RTI data must be real')
        if jac.shape!=(h,n,n+1) or path.shape!=(h,n) or any(v.shape!=(h,) for v in (plan,low,high)):
            raise ValueError('Inconsistent scalar RTI stages')
        if np.any(low>high):
            raise ValueError('Empty increment interval')
        mask = np.zeros((n,n+1),dtype=bool)
        for i,j in self.entries:
            mask[i,j] = True
        if np.any(jac[:,~mask]!=0.):
            raise ValueError('Jacobian has entries outside compiled pattern')
        tokens = np.column_stack((jac[:,mask],path,plan,low,high)).astype(np.float64)
        if not np.isfinite(tokens).all():
            raise ValueError('Nonfinite RTI tokens')
        return tokens

    def cpp_header(self, *, restart=None, terminal=None, polish=0):
        if restart is not None and (type(restart) is not int or not 1<=restart<=self.loops):
            raise ValueError('Restart period must be an integer between one and the loop count')
        reset = ''
        index = 'it'
        if restart is not None:
            reset = f'        const int local=it%{restart};\n        if(local==0) y=delta;\n'
            index = 'local'

        n = len(self.weights)
        if terminal is not None:
            if np.iscomplexobj(terminal):
                raise ValueError('Real terminal cost required')
            matrix = np.asarray(terminal,dtype=float)
            if (matrix.shape!=(n,n) or not np.isfinite(matrix).all()
                    or not np.array_equal(matrix,matrix.T) or np.linalg.eigvalsh(matrix)[0]<=0.):
                raise ValueError('Expected a symmetric positive definite terminal cost')
            rows = ','.join('{'+','.join(map(str,row))+'}' for row in matrix.tolist())
        else:
            rows = ''
        k = len(self.entries)
        weights = ','.join(map(str,self.weights))
        unpack = '\n'.join(f'        a[t][{i}][{j}]=p[{q}];' for q,(i,j) in enumerate(self.entries))
        return f"""#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
namespace wsp_rti {{
constexpr int H={self.horizon}, N={n}, K={k}, stride=K+N+3;
constexpr double W[N]={{{weights}}}, R={self.effort};
constexpr bool terminal_enabled={"true" if terminal is not None else "false"};
constexpr double terminal_cost[N][N]={{{rows}}};
using State=std::array<double,N>;
using Gram=std::array<State,N>;
using Stages=std::array<double,H>;
static inline bool solve(const double* input, std::size_t count, Stages& output, double& rate) noexcept {{
    if(!input || count!=H*stride) return false;
    double a[H][N][N+1]{{}};
    Gram gram{{}};
    double bound=R;
    for(int t=0;t<H;++t) {{
        const double* p=input+t*stride;
        for(int j=0;j<stride;++j) if(!std::isfinite(p[j])) return false;
        if(p[K+N+1]>p[K+N+2]) return false;
{unpack}
        Gram temp{{}},next{{}};
        for(int i=0;i<N;++i) for(int j=0;j<N;++j)
            for(int l=0;l<N;++l) temp[i][j]+=a[t][i][l]*gram[l][j];
        for(int i=0;i<N;++i) {{
            for(int j=0;j<N;++j) {{
                next[i][j]=a[t][i][N]*a[t][j][N];
                for(int l=0;l<N;++l) next[i][j]+=temp[i][l]*a[t][j][l];
            }}
            if(terminal_enabled && t==H-1) {{
                for(int j=0;j<N;++j) bound+=terminal_cost[i][j]*next[i][j];
            }} else bound+=W[i]*next[i][i];
        }}
        gram=next;
    }}
    if(!(bound>0.) || !std::isfinite(bound)) return false;
    const double step=1./bound;
    if(!std::isfinite(step)) return false;
    Stages y{{}},delta{{}};
    for(int it=0;it<{self.loops};++it) {{
{reset}        State x{{}},costate{{}};
        std::array<State,H> dx{{}};
        for(int t=0;t<H;++t) {{
            for(int i=0;i<N;++i) {{
                for(int j=0;j<N;++j) dx[t][i]+=a[t][i][j]*x[j];
                dx[t][i]+=a[t][i][N]*y[t];
            }}
            x=dx[t];
        }}
        for(int t=H-1;t>=0;--t) {{
            const double* p=input+t*stride+K;
            State back{{}};
            double grad=R*(p[N]+y[t]);
            for(int i=0;i<N;++i) {{
                if(terminal_enabled && t==H-1) {{
                    for(int j=0;j<N;++j) costate[i]+=terminal_cost[i][j]*(p[j]+dx[t][j]);
                }} else costate[i]+=W[i]*(p[i]+dx[t][i]);
                grad+=a[t][i][N]*costate[i];
                for(int j=0;j<N;++j) back[j]+=a[t][i][j]*costate[i];
            }}
            costate=back;
            const double v=y[t]-step*grad;
            if(!std::isfinite(v)) return false;
            const double update=std::clamp(v,p[N+1],p[N+2]);
            y[t]=update+({index}/({index}+3.))*(update-delta[t]);
            delta[t]=update;
        }}
    }}
{correction(polish)}    output=delta;
    rate=step;
    return true;
}}
}}
"""


def compile_rti(pattern, weights, effort, horizon, loops):
    if np.iscomplexobj(weights) or np.iscomplexobj(effort):
        raise ValueError('Real coefficients required')
    weights = np.asarray(weights,dtype=float)
    n = weights.size
    if weights.shape!=(n,) or n<1 or not np.isfinite(weights).all() or np.any(weights<0):
        raise ValueError('Expected finite nonnegative state weights')
    if not np.isfinite(effort) or effort<=0:
        raise ValueError('Expected positive finite effort')
    if any(type(x) is not int or x<1 for x in (horizon,loops)):
        raise ValueError('Expected positive integer horizon and iteration count')
    mask = np.asarray(pattern)
    if mask.dtype!=np.bool_ or mask.shape!=(n,n+1):
        raise ValueError('Expected boolean [A B] sparsity pattern')
    return ScalarRTI(horizon,tuple(weights.tolist()),float(effort),loops,tuple(zip(*np.nonzero(mask))))
