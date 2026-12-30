import subprocess

import numpy as np
import pytest

from wsp_compile.rti import compile_rti


def test_sparse_stage_encoding():
    model = compile_rti([[False,True]],[1.],3.,1,1)
    inputs = [np.array([[[0.,2.]]]),np.array([[1.]]),np.array([0.]),np.array([-1.]),np.array([1.])]
    assert model.pack(*inputs).tolist()==[[2.,1.,0.,-1.,1.]]
    for i,value in [(0,np.array([[[1.,2.]]])),(1,np.array([[np.inf]])),(2,np.array([1j])),
                    (3,np.array([2.])),(4,np.array([1.,1.]))]:
        with pytest.raises(ValueError):
            model.pack(*inputs[:i],value,*inputs[i+1:])


def test_exact_scalar_update(tmp_path):
    model = compile_rti([[False,True]],[1.],3.,1,1)
    (tmp_path/'rti.hpp').write_text(model.cpp_header())
    source = """
#include "rti.hpp"
using namespace wsp_rti;
int main() {
    double data[]{2.,1.,0.,-1.,1.};
    double rate=0.;
    Stages action{};
    if(!solve(data,5,action,rate) || std::abs(action[0]+2./7.)>1e-14) return 1;
    data[3]=-.1;
    if(!solve(data,5,action,rate) || action[0]!=-.1) return 2;
    if(solve(data,4,action,rate) || solve(nullptr,5,action,rate)) return 3;
    data[4]=-.2;
    if(solve(data,5,action,rate)) return 4;
    data[4]=INFINITY;
    if(solve(data,5,action,rate)) return 5;
    return 0;
}
"""
    subprocess.run(['g++','-x','c++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-','-o','verify'],
                   input=source,text=True,cwd=tmp_path,check=True)
    subprocess.run([str(tmp_path/'verify')],cwd=tmp_path,check=True)


def test_periodic_restart(tmp_path):
    model = compile_rti([[True,True]],[1.],1.,2,9)
    for invalid in (0,-1,10,1.5,True):
        with pytest.raises(ValueError):
            model.cpp_header(restart=invalid)
    (tmp_path/'rti.hpp').write_text(model.cpp_header(restart=3))
    source = """
#include "rti.hpp"
#include <cstdio>
using namespace wsp_rti;
int main() {
    double data[]{1.,1.,1.,0.,-1.,1.,1.,1.,-2.,0.,-.5,.5};
    double rate=0.;
    Stages action{};
    if(!solve(data,12,action,rate)) return 1;
    std::printf("%.17g %.17g",action[0],action[1]);
}
"""
    subprocess.run(['g++','-x','c++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-','-o','verify'],
                   input=source,text=True,cwd=tmp_path,check=True)
    actual = np.fromstring(subprocess.check_output([str(tmp_path/'verify')],text=True),sep=' ')
    delta = np.zeros(2)
    for block in range(3):
        y = delta
        for j in range(3):
            grad = np.array([[3.,1.],[1.,2.]])@y+[-1.,-2.]
            updated = np.clip(y-.25*grad,[-1.,-.5],[1.,.5])
            y = updated+j/(j+3.)*(updated-delta)
            delta = updated
    np.testing.assert_allclose(actual,delta,rtol=0.,atol=1.e-14)


def test_terminal_cost(tmp_path):
    model = compile_rti([[True,False,True],[False,True,True]],[1.,2.],.5,2,9)
    for invalid in ([[1.]],[[1.,2.],[0.,1.]],np.diag([1.,0.]),np.diag([1.,-1.]),
                    np.diag([1.,np.inf]),np.diag([1j,1.])):
        with pytest.raises(ValueError):
            model.cpp_header(terminal=invalid)
    terminal = np.array([[3.,-1.],[-1.,2.]])
    (tmp_path/'rti.hpp').write_text(model.cpp_header(terminal=terminal,restart=3))
    source = """
#include "rti.hpp"
#include <cstdio>
using namespace wsp_rti;
int main() {
    double data[]{1.,1.,1.,2.,1.,-1.,0.,-2.,2.,1.,2.,1.,-1.,-1.,3.,0.,-.5,.5};
    double rate=0.;
    Stages action{};
    if(!solve(data,18,action,rate)) return 1;
    std::printf("%.17g %.17g %.17g",rate,action[0],action[1]);
}
"""
    subprocess.run(['g++','-x','c++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-','-o','verify'],
                   input=source,text=True,cwd=tmp_path,check=True)
    actual = np.fromstring(subprocess.check_output([str(tmp_path/'verify')],text=True),sep=' ')
    sensitivity = np.array([[1.,0.],[2.,0.],[1.,2.],[2.,-1.]])
    weight = np.diag([1.,2.,0.,0.])
    weight[2:,2:] = terminal
    gram = sensitivity.T@weight@sensitivity
    linear = sensitivity.T@weight@[1.,-1.,-1.,3.]
    rate = 1./(.5+np.trace(gram))
    delta = np.zeros(2)
    for block in range(3):
        y = delta
        for j in range(3):
            grad = gram@y+.5*y+linear
            updated = np.clip(y-rate*grad,[-2.,-.5],[2.,.5])
            y = updated+j/(j+3.)*(updated-delta)
            delta = updated
    np.testing.assert_allclose(actual,np.r_[rate,delta],rtol=0.,atol=1.e-14)


def test_bounded_riccati_correction(tmp_path):
    model = compile_rti([[True,True]],[1.],1.,2,1)
    for invalid in (-1,1.5,True):
        with pytest.raises(ValueError):
            model.cpp_header(polish=invalid)
    source = """
#include "rti.hpp"
using namespace wsp_rti;
int main() {
    double data[]{1.,1.,1.,0.,-1.,.2,1.,1.,-2.,0.,-.5,.5};
    double rate=99.;
    Stages action{88.,77.};
    const bool accepted=solve(data,12,action,rate);
    if(EXHAUSTED) return accepted || rate!=99. || action[0]!=88. || action[1]!=77.;
    if(!accepted || std::abs(action[0]-1./6.)>1.e-14 || action[1]!=.5) return 2;
    data[4]=data[5]=-.25;
    if(!solve(data,12,action,rate) || action[0]!=-.25 || action[1]!=.5) return 3;
    return 0;
}
"""
    for cap in (1,6):
        (tmp_path/'rti.hpp').write_text(model.cpp_header(polish=cap))
        subprocess.run(['g++','-x','c++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-','-o','verify'],
                       input=source.replace('EXHAUSTED','true' if cap==1 else 'false'),text=True,
                       cwd=tmp_path,check=True)
        subprocess.run([str(tmp_path/'verify')],cwd=tmp_path,check=True)
