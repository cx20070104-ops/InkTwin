export const science = String.raw`# 力学与电磁学随记
## 一、单摆为什么有周期？
摆长为 $\ell$，摆角很小时，回复力与位移近似成正比。
$$\ddot{\theta}+\frac{g}{\ell}\theta=0\qquad T=2\pi\sqrt{\frac{\ell}{g}}$$
若摆长增至原来的 4 倍，周期就变为原来的 2 倍。
## 二、从力到能量
把弹簧缓慢拉长 $x$，外力做的功转化为弹性势能。
$$W=\int_0^x ks\,\mathrm{d}s=\frac{1}{2}kx^2$$
$$E=\frac{1}{2}mv^2+\frac{1}{2}kx^2=\frac{1}{2}kA^2$$
## 三、运动电荷与变化的磁场
磁场力垂直于速度方向，改变运动方向而不做功。
$$\vec{F}=q(\vec{E}+\vec{v}\times\vec{B})\qquad \vec{F}_B\cdot\vec{v}=0$$
对固定回路，磁通量随时间的变化会产生感应电动势。
$$\mathcal{E}=-\frac{\mathrm{d}\Phi_B}{\mathrm{d}t}\qquad \nabla\times\vec E=-\frac{\partial\vec B}{\partial t}$$
思考：如果磁通量保持不变，回路中的感应电动势是多少？`
export const templates = [
  ['一元二次方程', String.raw`x_{1,2}=\frac{-b\pm\sqrt{b^2-4ac}}{2a}`],
  ['定积分', String.raw`\int_0^1 x^2\,\mathrm{d}x=\frac{1}{3}`],
  ['极限', String.raw`\lim_{x\to 0}\frac{\sin x}{x}=1`],
  ['求和', String.raw`\sum_{k=1}^n k=\frac{n(n+1)}{2}`],
  ['矩阵', String.raw`\begin{pmatrix}a&b\\c&d\end{pmatrix}`],
  ['分段函数', String.raw`f(x)=\begin{cases}x^2 & x\ge 0\\-x & x<0\end{cases}`],
  ['质能关系', 'E=mc^2'],
  ['牛顿第二定律', String.raw`\sum\vec F=m\vec a`],
  ['单摆周期', String.raw`T=2\pi\sqrt{\frac{l}{g}}`],
  ['洛伦兹力', String.raw`\vec F=q(\vec E+\vec v\times\vec B)`],
  ['电磁感应', String.raw`\nabla\times\vec E=-\frac{\partial\vec B}{\partial t}`],
  ['薛定谔方程', String.raw`i\hbar\frac{\partial\psi}{\partial t}=\hat H\psi`],
  ['万有引力', String.raw`F=G\frac{m_1m_2}{r^2}`],
  ['电功率', String.raw`P=UI=I^2R=\frac{U^2}{R}`],
]
