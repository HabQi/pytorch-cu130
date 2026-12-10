# 用于实时辐射场渲染的三维高斯泼溅

**英文标题：** 3D Gaussian Splatting for Real-Time Radiance Field Rendering  
**作者：** Bernhard Kerbl\*、Georgios Kopanas\*、Thomas Leimkühler、George Drettakis  
**机构：** Inria、Université Côte d’Azur（法国，Kerbl、Kopanas、Drettakis）；Max-Planck-Institut für Informatik（德国，Leimkühler）  
**联系方式：** `bernhard.kerbl@inria.fr`、`georgios.kopanas@inria.fr`、`thomas.leimkuehler@mpi-inf.mpg.de`、`george.drettakis@inria.fr`  
**版本：** SIGGRAPH 2023，ACM Transactions on Graphics，第 42 卷第 4 期，PDF 页脚标为 2023 年 8 月。  
**原文件：** [3DGS.pdf](3DGS.pdf)（Inria 项目页提供的 14 页版本）；[项目页](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)。

\* 两位作者对论文贡献相同。

> 译稿按本地 PDF 的句子与段落顺序翻译摘要、正文、致谢、附录 A–D、图表说明及脚注，保留原公式、图表和算法编号。参考文献按原 PDF 第 12–13 页的顺序收录，共 61 条，文中编号可跳转至对应条目。
> splatting 译为“泼溅”，指将图元投影后的覆盖贡献写入图像；splat 视语境译为“泼溅图元”或“泼溅”。radiance field 译为“辐射场”，novel-view synthesis 译为“新视角合成”，rasterization 译为“光栅化”，densification 译为“增密”，transmittance 译为“透射率”。
> 插图从本地 PDF 裁切，图内英文保留并在图注下说明。表格以 Markdown 转写。最先进水平和性能比较均指论文发表时的实验语境。
> **译注：** 本地 PDF 首页的 ACM 引用格式和版权栏留有模板字段（2018、卷期 0、文章号 0 及占位 DOI）；论文页脚标注 2023 年 8 月、第 42 卷第 4 期。正式出版 DOI 为 [10.1145/3592433](https://doi.org/10.1145/3592433)。

![图 1](3DGS_译文图像/figure_01.png)

**图 1：** 我们的方法能实时渲染辐射场，质量与此前效果最佳的方法 <sup>[&#91;3&#93;](#ref-3)</sup> 相当，所需优化时间则可与此前最快的方法 <sup>[&#91;13&#93;](#ref-13)[&#91;32&#93;](#ref-32)</sup> 相比。
实现这一性能的关键是把新颖的 3D 高斯场景表示与实时可微渲染器结合起来，从而显著加速场景优化和新视角合成。
当训练时间与 InstantNGP <sup>[&#91;32&#93;](#ref-32)</sup> 相当时，我们的质量与之接近；该质量已是其所能达到的上限，而我们训练 51 分钟即可达到当时最先进的质量，甚至略优于 Mip-NeRF360 <sup>[&#91;3&#93;](#ref-3)</sup>。

*图中文字：* Ground Truth 为真值；Ours 为本文方法；Train 为训练时间，PSNR 为峰值信噪比，fps 为每秒帧数。

## 摘要

近期，辐射场方法彻底改变了从多张照片或视频拍摄的场景中合成新视角的方式。
然而，要获得高视觉质量，仍需使用训练和渲染代价都很高的神经网络，而近期速度更快的方法不可避免地以画质换取速度。
对于无界的完整场景（相对于孤立物体），当渲染分辨率为 1080p 时，当时没有方法能达到实时显示帧率。
我们引入三个关键要素，在保持有竞争力的训练时间的同时达到当时最先进的视觉质量，并实现 1080p 分辨率下高质量的实时（$\geq 30$ fps）新视角合成。
首先，我们从相机标定生成的稀疏点出发，以 3D 高斯表示场景，保留连续体积辐射场中有利于场景优化的性质，同时避免在空白空间进行不必要的计算；其次，我们交替执行 3D 高斯优化和密度控制，尤其是优化各向异性协方差，以准确表示场景；最后，我们开发了一个考虑可见性的快速渲染算法，支持各向异性泼溅，既能加快训练，也能实现实时渲染。
我们在多个通用数据集上展示了当时最先进的视觉质量和实时渲染能力。

**CCS 分类：** 计算方法 → 渲染；基于点的模型；光栅化；机器学习方法。

**关键词：** 新视角合成、辐射场、3D 高斯、实时渲染。

## 1 引言

网格和点是最常见的三维场景表示，因为它们是显式的，适合使用 GPU／CUDA 进行快速光栅化。
相比之下，近期的神经辐射场（NeRF）方法建立在连续场景表示之上，通常通过体积光线步进来优化多层感知机（MLP），以便为拍摄得到的场景合成新视角。
同样，当时效率最高的辐射场方案使用连续表示，具体通过插值体素网格 <sup>[&#91;13&#93;](#ref-13)</sup>、哈希网格 <sup>[&#91;32&#93;](#ref-32)</sup> 或点 <sup>[&#91;55&#93;](#ref-55)</sup> 中存储的值来实现。
这些方法的连续性有助于优化，但渲染所需的随机采样成本较高，还可能产生噪声。
我们提出一种兼具两类方法优势的新方法：3D 高斯表示能在有竞争力的训练时间内优化到当时最先进（SOTA）的视觉质量，而基于图块的泼溅方法可在多个既有数据集 <sup>[&#91;3&#93;](#ref-3)[&#91;19&#93;](#ref-19)[&#91;23&#93;](#ref-23)</sup> 上以 1080p 分辨率实时渲染出同等水平的画质（见图 1）。

我们的目标是实时渲染由多张照片拍摄的场景，并在典型真实场景上以可与此前最高效方法相比的优化速度构建场景表示。
近期方法能够快速训练 <sup>[&#91;13&#93;](#ref-13)[&#91;32&#93;](#ref-32)</sup>，但很难达到当时最先进的 NeRF 方法 Mip-NeRF360 <sup>[&#91;3&#93;](#ref-3)</sup> 的视觉质量，而后者的训练最长需要 48 小时。
速度快但质量较低的辐射场方法可视场景达到交互级的渲染速度（每秒 10–15 帧），却无法在高分辨率下实现实时渲染。

我们的方案由三个主要部分组成。
首先，我们引入灵活且富有表达力的 3D 高斯场景表示。
我们使用与此前 NeRF 类方法相同的输入，即通过运动恢复结构（SfM）<sup>[&#91;44&#93;](#ref-44)</sup> 标定的相机，并利用 SfM 自然产出的稀疏点云初始化 3D 高斯集合。
大多数基于点的方法需要多视角立体（MVS）数据 <sup>[&#91;1&#93;](#ref-1)[&#91;25&#93;](#ref-25)[&#91;39&#93;](#ref-39)</sup>，而我们仅输入 SfM 点即可得到高质量结果。
值得一提的是，在 NeRF 合成数据集上，即使执行随机初始化，我们的方法也能达到很高的质量。
我们表明，3D 高斯是一项很好的选择：它既是可微的体积表示，又能投影到二维并采用标准 $\alpha$ 混合来高效光栅化，其图像形成模型与 NeRF 等价。
方法的第二个部分是优化 3D 高斯的属性，包括三维位置、不透明度 $\alpha$、各向异性协方差及球谐（SH）系数，并与自适应密度控制交替执行，在优化过程中添加高斯，偶尔也移除高斯。
优化过程生成了较为紧凑、非结构化且精确的场景表示（在所有测试场景中为 100 万至 500 万个高斯）。
第三个也是最后一个部分是实时渲染方案，它使用快速 GPU 排序算法，并借鉴近期工作 <sup>[&#91;27&#93;](#ref-27)</sup> 所用的基于图块的光栅化。
借助 3D 高斯表示，我们可以通过排序和 $\alpha$ 混合执行符合可见性顺序的各向异性泼溅，并通过追踪遍历所需数量的已排序泼溅图元，实现快速而准确的反向传播。

总的来说，我们的贡献如下。

- 引入各向异性 3D 高斯，作为高质量、非结构化的辐射场表示。
- 提出一种 3D 高斯属性优化方法，与自适应密度控制交替执行，为拍摄得到的场景构建高质量表示。
- 提出面向 GPU 的快速可微渲染方法，该方法考虑可见性，支持各向异性泼溅和快速反向传播，以实现高质量的新视角合成。

在既有数据集上的结果表明，我们可以从多视角拍摄数据优化 3D 高斯，质量达到或超过此前效果最好的隐式辐射场方法。
我们也能以与最快方法相近的速度和质量完成训练，并首次对新视角合成实现高质量的实时渲染。

## 2 相关工作

我们先简要回顾传统重建方法，再讨论基于点的渲染与辐射场工作及其相似之处；辐射场涉及范围很广，因此这里只介绍直接相关的工作。
如需了解该领域的全貌，请参阅近期的综述 <sup>[&#91;49&#93;](#ref-49)[&#91;54&#93;](#ref-54)</sup>。

### 2.1 传统场景重建与渲染

最早的新视角合成方法基于光场，最初采用密集采样 <sup>[&#91;16&#93;](#ref-16)[&#91;28&#93;](#ref-28)</sup>，随后支持非结构化拍摄 <sup>[&#91;6&#93;](#ref-6)</sup>。
运动恢复结构（SfM）<sup>[&#91;44&#93;](#ref-44)</sup> 的出现开辟了一个全新方向，即利用一组照片合成新视角。
SfM 在标定相机的同时估计出稀疏点云，早期这个点云用于对三维空间进行简单的可视化。
之后，多视角立体（MVS）发展出一系列效果出色的完整三维重建算法 <sup>[&#91;15&#93;](#ref-15)</sup>，进而促成多种视角合成算法 <sup>[&#91;7&#93;](#ref-7)[&#91;11&#93;](#ref-11)[&#91;19&#93;](#ref-19)[&#91;25&#93;](#ref-25)</sup>。
这些方法都把输入图像重投影到新视角的相机中进行混合，并用几何信息引导重投影。
这些方法在许多情况下都能得到出色的结果，但通常无法彻底解决未重建区域的问题，或消除 MVS 产生不存在的几何结构所造成的“过度重建”。
近期神经渲染算法 <sup>[&#91;49&#93;](#ref-49)</sup> 显著减少了这类伪影，并省去了在 GPU 中存放全部输入图像的高额成本，在多数方面超越了这些方法。

### 2.2 神经渲染与辐射场

深度学习技术很早就被用于新视角合成 <sup>[&#91;12&#93;](#ref-12)[&#91;59&#93;](#ref-59)</sup>，卷积神经网络（CNN）被用来估计混合权重 <sup>[&#91;19&#93;](#ref-19)</sup>，也被用于纹理空间方案 <sup>[&#91;38&#93;](#ref-38)[&#91;50&#93;](#ref-50)</sup>。
依赖 MVS 几何是这些方法大多存在的主要缺点，此外，使用 CNN 生成最终渲染结果往往会引发时序闪烁。

Soft3D <sup>[&#91;33&#93;](#ref-33)</sup> 开创了用于新视角合成的体积表示，后续工作将深度学习与体积光线步进结合起来 <sup>[&#91;22&#93;](#ref-22)[&#91;43&#93;](#ref-43)</sup>，以连续可微的密度场表示几何。
体积光线步进渲染需要大量采样点来查询体积，因此开销很大。
神经辐射场（NeRF）<sup>[&#91;31&#93;](#ref-31)</sup> 引入重要性采样和位置编码以改善质量，但使用了较大的多层感知机，影响了速度。
NeRF 的成功催生了大量同时研究质量与速度的后续方法，这些方法常引入正则化策略，当时新视角合成画质最先进的是 Mip-NeRF360 <sup>[&#91;3&#93;](#ref-3)</sup>。
尽管其渲染画质十分出色，训练和渲染时间仍然很长；我们能在快速训练和实时渲染的同时达到这一画质，某些情况下甚至超过它。

近期方法主要通过三项设计选择加速训练和／或渲染：用空间数据结构存储（神经）特征，供体积光线步进时插值；采用不同编码；以及调整 MLP 容量。
这些方法包括多种空间离散化形式 <sup>[&#91;8&#93;](#ref-8)[&#91;9&#93;](#ref-9)[&#91;13&#93;](#ref-13)[&#91;14&#93;](#ref-14)[&#91;21&#93;](#ref-21)[&#91;35&#93;](#ref-35)[&#91;48&#93;](#ref-48)[&#91;53&#93;](#ref-53)[&#91;57&#93;](#ref-57)</sup>、码本 <sup>[&#91;47&#93;](#ref-47)</sup> 和哈希表等编码 <sup>[&#91;32&#93;](#ref-32)</sup>，因而可以使用更小的 MLP，或完全省去神经网络 <sup>[&#91;13&#93;](#ref-13)[&#91;46&#93;](#ref-46)</sup>。
其中最突出的是 InstantNGP <sup>[&#91;32&#93;](#ref-32)</sup> 和 Plenoxels <sup>[&#91;13&#93;](#ref-13)</sup>，前者使用哈希网格和占用网格加速计算，并以较小的 MLP 表示密度和外观；后者利用稀疏体素网格插值得到连续密度场，能够完全省去神经网络。
两者都依赖球谐函数：前者直接表示方向效应，后者则对颜色网络的输入进行编码。

> **译注：** 原文这一句按前文顺序把“直接表示方向效应”归于 InstantNGP，把“编码颜色网络输入”归于 Plenoxels。按紧邻上文对 Plenoxels 无需神经网络的描述，以及两篇论文所述实现，这里的前者和后者疑似互换。

虽然这两种方法都能给出很好的结果，但取决于场景和拍摄类型，它们仍可能难以高效表示空白空间。
此外，画质在很大程度上受用于加速的结构化网格的选择所限，渲染速度则受限于光线步进中查询众多样本的需求。
我们采用显式、非结构化且适合 GPU 的 3D 高斯，无需神经网络组件即可获得更快的渲染速度和更好的画质。

### 2.3 基于点的渲染与辐射场

基于点的方法可以高效渲染彼此分离的非结构化几何样本，即点云 <sup>[&#91;17&#93;](#ref-17)</sup>。
最简单的点采样渲染 <sup>[&#91;18&#93;](#ref-18)</sup> 以固定大小光栅化一组非结构化的点，可借助图形 API 原生支持的点图元 <sup>[&#91;40&#93;](#ref-40)</sup>，或采用 GPU 上的并行软件光栅化 <sup>[&#91;26&#93;](#ref-26)[&#91;42&#93;](#ref-42)</sup>。
点采样渲染忠实地反映了底层数据，但会出现空洞和锯齿，而且严格来说是不连续的。
高质量点渲染领域的开创性工作通过“泼溅”覆盖范围大于一个像素的点图元来处理这些问题，例如使用圆盘、椭圆盘、椭球或表面元 <sup>[&#91;5&#93;](#ref-5)[&#91;34&#93;](#ref-34)[&#91;36&#93;](#ref-36)[&#91;61&#93;](#ref-61)</sup>。

近期，可微的基于点的渲染方法获得了关注 <sup>[&#91;52&#93;](#ref-52)[&#91;56&#93;](#ref-56)</sup>。
有些方法为点附加神经特征，再使用 CNN 渲染 <sup>[&#91;1&#93;](#ref-1)[&#91;39&#93;](#ref-39)</sup>，由此实现快速乃至实时的视角合成；不过，它们仍依赖 MVS 提供初始几何，因此也继承了 MVS 的伪影，尤其容易在无纹理区域、光亮表面或细小结构等困难情形中出现过度或不足重建。

基于点的 $\alpha$ 混合与 NeRF 式体积渲染采用的图像形成模型本质相同。
具体而言，沿一条光线进行体积渲染时，颜色 $C$ 由下式给出：

$$
C=\sum_{i=1}^{N}T_i\bigl(1-\exp(-\sigma_i\delta_i)\bigr)\mathbf{c}_i,
\qquad T_i=\exp\!\left(-\sum_{j=1}^{i-1}\sigma_j\delta_j\right),
\tag{1}
$$

其中沿光线以间隔 $\delta_i$ 对密度 $\sigma$、透射率 $T$ 和颜色 $\mathbf{c}$ 采样。
上式可改写为

$$
C=\sum_{i=1}^{N}T_i\alpha_i\mathbf{c}_i,
\tag{2}
$$

其中 $\alpha_i=(1-\exp(-\sigma_i\delta_i))$，$T_i=\prod_{j=1}^{i-1}(1-\alpha_i)$。

> **译注：** 式（2）后的连乘因子在原文写为 $\alpha_i$。根据式（1）的前缀和与式（3）的前缀积，该处的下标应为乘积索引 $j$。

典型的基于神经点的方法（例如 <sup>[&#91;24&#93;](#ref-24)[&#91;25&#93;](#ref-25)</sup>）通过混合与像素重叠的有序点集合 $\mathcal{N}$ 来计算像素颜色 $C$：

$$
C=\sum_{i\in\mathcal{N}}c_i\alpha_i\prod_{j=1}^{i-1}(1-\alpha_j),
\tag{3}
$$

其中 $\mathbf{c}_i$ 是各点的颜色，$\alpha_i$ 由协方差为 $\Sigma$ 的二维高斯 <sup>[&#91;56&#93;](#ref-56)</sup> 的取值乘以学习得到的逐点不透明度给出。

从式（2）和式（3）可以清楚地看出，这两种方法采用相同的图像形成模型。
不过，渲染算法有很大差异。
NeRF 是隐式表示空白和占用空间的连续表示，需要代价很高的随机采样来找出式（2）中的样本，因此会带来噪声和计算开销。
点则构成非结构化的离散表示，具有足够的灵活性，可以像 NeRF 一样添加、移除和移动几何。
如先前工作 <sup>[&#91;25&#93;](#ref-25)</sup> 所示，这可以通过优化不透明度与位置实现，同时避开完整体积表示的缺点。

Pulsar <sup>[&#91;27&#93;](#ref-27)</sup> 能够快速光栅化球体，为我们设计基于图块和排序的渲染器提供了启发。
不过，根据上述分析，我们希望对已排序的泼溅图元保留（近似的）传统 $\alpha$ 混合，以获得体积表示的优势，因此我们的光栅化遵循可见性顺序，而 Pulsar 的方法与顺序无关。
此外，我们对像素中的所有泼溅图元反向传播梯度，并光栅化各向异性的泼溅图元。
这些要素都有助于提高结果的视觉质量（见第 7.3 节）。
此外，上文提到的先前方法也使用 CNN 渲染，这会造成时序不稳定。
尽管如此，Pulsar <sup>[&#91;27&#93;](#ref-27)</sup> 和 ADOP <sup>[&#91;39&#93;](#ref-39)</sup> 的渲染速度激发了我们开发快速渲染方案的想法。

Neural Point Catacaustics <sup>[&#91;24&#93;](#ref-24)</sup> 主要研究镜面效应，其中基于点的漫反射渲染分支使用 MLP 克服了这种时序不稳定，但仍需要输入 MVS 几何。
该类方法中最新的一项工作 <sup>[&#91;58&#93;](#ref-58)</sup> 无需 MVS，也使用球谐函数处理方向；然而它仅能处理单物体场景，并且需要用掩码初始化。
虽然它在分辨率和点数较低时速度较快，但能否扩展到典型数据集 <sup>[&#91;3&#93;](#ref-3)[&#91;19&#93;](#ref-19)[&#91;23&#93;](#ref-23)</sup> 的场景尚不明确。
我们使用 3D 高斯获得更灵活的场景表示，无需 MVS 几何，并使用基于图块的算法实时渲染投影后的高斯。

近期一种方法 <sup>[&#91;55&#93;](#ref-55)</sup> 用点和径向基函数表示辐射场。
该方法在优化中对点实施剪枝和增密，但采用体积光线步进，无法达到实时显示帧率。

在人体表演捕捉领域，3D 高斯曾被用于表示捕获的人体 <sup>[&#91;37&#93;](#ref-37)[&#91;45&#93;](#ref-45)</sup>，最近也被用于结合体积光线步进完成视觉任务 <sup>[&#91;51&#93;](#ref-51)</sup>。
类似情形下也有人提出神经体积图元 <sup>[&#91;29&#93;](#ref-29)</sup>。
这些方法启发了我们选择 3D 高斯来表示场景，但它们聚焦于重建和渲染单个孤立物体（人体或人脸）的特定情形，因此场景的深度复杂度很低。
我们通过优化各向异性协方差、交替执行优化与密度控制，并采用高效的深度排序来渲染，因此能够处理包含背景、具有高深度复杂度的完整复杂场景，室内室外均可。

## 3 概述

我们的方法输入一组静态场景图像及对应的相机，这些相机经过 SfM <sup>[&#91;41&#93;](#ref-41)</sup> 标定，标定过程同时产出稀疏点云。
我们以这些点创建一组 3D 高斯（第 4 节），每个高斯由位置（均值）、协方差矩阵和不透明度 $\alpha$ 定义，因而能以非常灵活的方式进行优化。
这样得到的三维场景表示相当紧凑，部分原因在于高度各向异性的体积泼溅图元可紧凑地表示细小结构。
辐射场与方向相关的外观分量（颜色）按照惯例用球谐函数（SH）表示 <sup>[&#91;13&#93;](#ref-13)[&#91;32&#93;](#ref-32)</sup>。
随后，我们的算法交替进行一系列 3D 高斯参数（位置、协方差、$\alpha$ 和 SH 系数）的优化，以及用于自适应控制高斯密度的操作，从而构建辐射场表示（第 5 节）。

方法的效率来自基于图块的光栅化器（第 6 节），它支持各向异性泼溅图元的 $\alpha$ 混合，并借助快速排序遵循可见性顺序。
这一光栅化器还通过跟踪累积的 $\alpha$ 值来加速反向传播，而且对接收梯度的高斯数量不设上限。
方法概览见图 2。

![图 2](3DGS_译文图像/figure_02.png)

**图 2：** 优化从稀疏 SfM 点云开始，并创建一组 3D 高斯。
然后我们优化这组高斯并自适应地控制其密度。
优化期间，我们使用快速的基于图块的渲染器，因此训练用时可与当时最先进的快速辐射场方法相比。
训练完成后，渲染器可以让用户在多种场景中实时漫游。

*图中文字：* SfM Points 为 SfM 点；Initialization 为初始化；3D Gaussians 为 3D 高斯；Camera 为相机；Projection 为投影；Adaptive Density Control 为自适应密度控制；Differentiable Tile Rasterizer 为可微的图块光栅化器；Image 为图像；Operation Flow 为操作流；Gradient Flow 为梯度流。

## 4 可微的 3D 高斯泼溅

我们的目标是从一组没有法向量的稀疏（SfM）点出发，优化能实现高质量新视角合成的场景表示。
为此，需要一种继承可微体积表示特性、同时具备非结构化和显式特性的图元，以支持极快的渲染。
我们选用 3D 高斯，它是可微的，且容易投影为二维泼溅图元，因而可以快速进行 $\alpha$ 混合来渲染。

我们的表示与此前使用二维点的方法 <sup>[&#91;25&#93;](#ref-25)[&#91;56&#93;](#ref-56)</sup> 相似，这些方法将每个点视为带法向量的小型平面圆盘。
由于 SfM 点极为稀疏，估计法向量十分困难。
同样，优化由此估计出的高噪声法向量也很困难。
我们用一组无需法向量的 3D 高斯来建模几何。
每个高斯用世界空间中的完整三维协方差矩阵 $\Sigma$ <sup>[&#91;60&#93;](#ref-60)</sup> 定义，以点（均值）$\mu$ 为中心：

$$
G(x)=e^{-\frac12(x)^T\Sigma^{-1}(x)}
\tag{4}
$$

在混合过程中，该高斯乘以 $\alpha$。

> **译注：** 式（4）的指数在原文写作 $(x)^T\Sigma^{-1}(x)$，没有显式写出均值 $\mu$。若 $x$ 表示相对中心的位移，原式与上文一致；若 $x$ 表示世界坐标，则须在式中写为 $x-\mu$。

然而，要进行渲染，必须将 3D 高斯投影到二维。
Zwicker et al. <sup>[&#91;60&#93;](#ref-60)</sup> 展示了如何将其投影到图像空间。
给定观察变换 $W$，相机坐标中的协方差矩阵 $\Sigma'$ 为：

$$
\Sigma'=JW\Sigma W^T J^T
\tag{5}
$$

其中 $J$ 是投影变换的仿射近似的雅可比矩阵。
Zwicker et al. <sup>[&#91;60&#93;](#ref-60)</sup> 还表明，去掉 $\Sigma'$ 的第三行和第三列会得到一个 $2\times2$ 的协方差矩阵，其结构和性质与先前工作 <sup>[&#91;25&#93;](#ref-25)</sup> 从带法向量的平面点出发得到的矩阵相同。

一个直接的做法是优化协方差矩阵 $\Sigma$，得到表示辐射场的 3D 高斯。
不过，协方差矩阵只有在半正定时才有物理意义。
我们对所有参数使用梯度下降来优化，这一过程难以约束为始终产出有效矩阵，更新步骤和梯度很容易导致无效的协方差矩阵。

因此，我们选择了一种更直观、表达能力等同的表示来优化。
3D 高斯的协方差矩阵 $\Sigma$ 类似于对一个椭球形态的描述。
给定缩放矩阵 $S$ 和旋转矩阵 $R$，可以求得对应的 $\Sigma$：

$$
\Sigma=RSS^TR^T
\tag{6}
$$

为独立优化这两个因素，我们分别存储它们，即用 3D 向量 $s$ 表示缩放，用四元数 $q$ 表示旋转。
它们很容易转换为对应的矩阵后再组合，只需确保将 $q$ 归一化得到有效的单位四元数。

为了避免训练时自动微分带来的显著开销，我们显式推导了所有参数的梯度。
具体的导数计算见附录 A。

这种适合优化的各向异性协方差表示让 3D 高斯能够通过优化适应所拍摄场景中的不同几何形状，从而形成相当紧凑的表示。
图 3 展示了这类情况。

![图 3](3DGS_译文图像/figure_03.png)

**图 3：** 我们将优化后的 3D 高斯缩小 60% 以对其进行可视化（最右）。
图中清楚地显示了优化后的 3D 高斯如何以各向异性的形状紧凑地表示复杂几何。
左侧是实际渲染图像。

*图中文字：* Original 为原始大小；Shrunken Gaussians 为缩小后的高斯。

## 5 带 3D 高斯自适应密度控制的优化

优化是我们方法的核心，它构建一组密集的 3D 高斯来准确表示场景，用于自由视角合成。
除了位置 $p$、$\alpha$ 和协方差 $\Sigma$，我们还优化表示每个高斯颜色 $c$ 的 SH 系数，以正确捕获场景随视角变化的外观。
这些参数的优化与控制高斯密度的操作交替执行，从而更好地表示场景。

### 5.1 优化

优化基于反复渲染并将渲染图像与拍摄数据集中的训练视图进行比较。
由于从三维投影到二维存在歧义，几何结构难免会被放在错误位置。
因此，优化既要能够创建几何结构，又要能够在几何结构位置错误时将其移除或移动。
3D 高斯协方差参数的质量对表示的紧凑性至关重要，因为大面积的均匀区域可以用少量大型各向异性高斯表示。

与近期的最佳实践 <sup>[&#91;13&#93;](#ref-13)[&#91;46&#93;](#ref-46)</sup> 一样，我们采用随机梯度下降技术进行优化，充分利用标准 GPU 加速框架，并为某些操作添加自定义 CUDA 内核。
特别是，快速光栅化（第 6 节）对优化效率至关重要，因为光栅化是优化中的主要计算瓶颈。

我们对 $\alpha$ 使用 sigmoid 激活，将其约束在 $[0,1)$ 范围内并获得平滑梯度；基于类似考虑，对协方差中的尺度使用指数激活。
我们用各向同性高斯来估计初始协方差矩阵，各轴的尺度均等于到最近三个点的平均距离。
我们采用类似 Plenoxels <sup>[&#91;13&#93;](#ref-13)</sup> 的标准指数衰减调度，但只对位置使用。
损失函数由 L1 与 D-SSIM 项组合而成：

$$
\mathcal{L}=(1-\lambda)\mathcal{L}_1+\lambda\mathcal{L}_{\mathrm{D\text{-}SSIM}}
\tag{7}
$$

所有测试均使用 $\lambda=0.2$。
学习率调度及其他细节见第 7.1 节。

### 5.2 高斯的自适应控制

我们从 SfM 提供的初始稀疏点集出发，用我们的方法自适应地控制高斯的数量和单位体积内的密度[^density]，逐步将稀疏的初始高斯集合转变为更密集、参数更准确、更能代表场景的高斯集合。
优化预热后（见第 7.1 节），我们每 100 次迭代增密一次，并移除基本透明的高斯，即 $\alpha$ 低于阈值 $\epsilon_\alpha$ 的高斯。

[^density]: 这里的高斯密度指单位体积内的高斯数量，有别于 NeRF 文献中的密度 $\sigma$。

对高斯的自适应控制需要填充空白区域。
其关注点既有缺失几何特征的区域（“重建不足”），也有场景中被高斯大面积覆盖的区域（通常对应“过度重建”）。
我们观察到，两者的观察空间位置梯度都很大。
从直觉上看，这可能是因为这些区域尚未得到充分重建，优化正在尝试移动高斯来修正这一问题。

由于这两种情况都适合增密，我们对观察空间位置梯度的平均模长超过阈值 $\tau_{\mathrm{pos}}$ 的高斯进行增密，测试中该阈值设为 0.0002。
下面介绍这一过程的细节，参见图 4。

对于重建不足区域的小高斯，我们需要覆盖必须补建的新几何结构。
为此，较好的做法是克隆高斯，即创建一个大小相同的副本，并沿位置梯度方向移动它。

另一方面，高方差区域的大高斯需要拆分成更小的高斯。
我们用两个新高斯替换这种高斯，并将它们的尺度除以实验确定的因子 $\phi=1.6$。
我们还用原来的 3D 高斯作为概率密度函数进行采样，初始化它们的位置。

第一种情况中，我们检测并处理同时增加系统总体积和高斯数量的需求；第二种情况中，我们保持总体积并增加高斯数量。
与其他体积表示类似，优化可能陷入在输入相机附近存在漂浮伪影的状态，这在我们的方法中可能导致高斯密度无端增加。
抑制高斯数量增长的一种有效做法是每隔 $N=3000$ 次迭代就把 $\alpha$ 设为接近零。
随后的优化会在需要时增加相应高斯的 $\alpha$，并允许我们按上文所述剔除 $\alpha$ 小于 $\epsilon_\alpha$ 的高斯。
高斯可能变小或变大，并可能与其他高斯大幅重叠，但我们定期移除世界空间中很大的高斯，以及在观察空间中投影覆盖范围很大的高斯。
该策略能够较好地控制高斯总数。
模型中的高斯始终是欧氏空间中的图元；相较于其他方法 <sup>[&#91;3&#93;](#ref-3)[&#91;13&#93;](#ref-13)</sup>，我们无需用空间压缩、扭曲或投影策略来处理远处或较大的高斯。

![图 4](3DGS_译文图像/figure_04.png)

**图 4：** 我们的自适应高斯增密方案。
上排（重建不足）：小尺度几何（黑色轮廓）未被充分覆盖时，我们克隆对应的高斯。
下排（过度重建）：若小尺度几何由一个大泼溅图元表示，则将它一分为二。

*图中文字：* Under-Reconstruction 为重建不足；Over-Reconstruction 为过度重建；Clone 为克隆；Split 为拆分；Optimization Continues 为继续优化。

## 6 高斯的快速可微光栅化器

我们的目标是实现整体快速渲染和快速排序，以支持近似 $\alpha$ 混合，包括对各向异性的泼溅图元进行混合，同时避开以往工作 <sup>[&#91;27&#93;](#ref-27)</sup> 对可接收梯度的泼溅图元数量所设的硬性上限。

为达到这些目标，我们受到近期软件光栅化方法 <sup>[&#91;27&#93;](#ref-27)</sup> 的启发，为高斯泼溅图元设计了一个按图块运行的光栅化器，可以一次为整幅图像预排序图元，避免先前 $\alpha$ 混合方案 <sup>[&#91;24&#93;](#ref-24)[&#91;25&#93;](#ref-25)</sup> 受制于逐像素排序的开销。
我们的快速光栅化器能高效地对任意数量的已混合高斯反向传播，所需额外显存很少，每个像素仅有固定开销。
我们的光栅化流水线完全可微，通过投影至二维（第 4 节），可以像先前的二维泼溅方法 <sup>[&#91;25&#93;](#ref-25)</sup> 那样光栅化各向异性的泼溅图元。

我们先将屏幕分成 $16\times16$ 的图块，随后按视锥体和各图块剔除 3D 高斯。
具体而言，只保留其 99% 置信区间与视锥体相交的高斯。
此外，我们利用保护带直接剔除处于极端位置的高斯，即均值靠近近裁剪平面且位于视锥体外很远的高斯，因为它们投影后的二维协方差难以稳定计算。
接着，我们根据每个高斯重叠的图块数量创建相应数量的实例，为每个实例分配一个结合观察空间深度与图块 ID 的键。
随后用一次快速 GPU 基数排序 <sup>[&#91;30&#93;](#ref-30)</sup> 按这些键对高斯排序。
注意，点不再逐像素排序，混合仅基于此次排序。
因此，在某些配置下，$\alpha$ 混合是近似的。
不过，当泼溅图元接近单个像素的大小时，这种近似误差就可以忽略。
我们发现，这一选择极大地提高了训练和渲染效率，并且在已收敛的场景中不会产生可见伪影。

高斯排序后，我们确定每个图块对应的深度排序序列中第一项和最后一项，为各图块建立列表。
光栅化时，我们为每个图块启动一个线程块。
每个线程块首先协作地把多组高斯载入共享内存，再对给定像素从前向后遍历列表以累积颜色与 $\alpha$ 值，尽量发挥数据载入、共享和处理的并行性。
当像素中的 $\alpha$ 达到目标饱和度时，相应线程停止。
我们定期检查图块中的线程，所有像素均已饱和（即 $\alpha$ 趋于 1）时，结束整个图块的处理。
排序细节和整个光栅化流程的概览见附录 C。

光栅化时，$\alpha$ 饱和是唯一的停止条件。
与以前的方法不同，我们不限制参与混合并接收梯度更新的图元数量。
这样做是为了让方法能够处理并准确学习深度复杂度任意且可变的场景，而无需针对场景调整超参数。
因此，在反向传播时，必须恢复前向传播中每个像素参与混合的完整点序列。
一种方案是在全局内存中为每个像素储存任意长度的混合点列表 <sup>[&#91;25&#93;](#ref-25)</sup>。
为了避免由此造成的动态内存管理开销，我们选择再次遍历每个图块的列表，复用前向传播中已排序的高斯数组和图块区间。
为了便于计算梯度，此时改为从后向前遍历。

遍历从影响该图块任意一个像素的最后一个点开始，线程再次协作将点载入共享内存。
此外，一个像素只有在当前点的深度不超过前向传播中最后一个为该像素贡献颜色的点的深度时，才开始对该点执行开销较高的重叠测试和后续处理。
计算第 4 节所述梯度需要知道原混合过程每一步的累积不透明度。
在反向传播中，我们无需遍历显式存储的一串逐步减小的不透明度，只需存储前向传播结束时的总累积不透明度，即可恢复中间值。
具体而言，每个点存储前向过程中最终累积的不透明度 $\alpha$；从后向前遍历时，我们将其除以每个点的 $\alpha$，以取得计算梯度所需的系数。

> **译注：** 这段按原文保留“每个点存储”及“除以每个点的 $\alpha$”的表述。逐像素的前缀透射率遵循式（3）中的 $1-\alpha_j$ 连乘，逆向恢复时应按该递推理解。数值处理细节见附录 C。

## 7 实现、结果与评估

接下来，我们介绍部分实现细节，展示实验结果，评估本算法与以往方法的对比，并给出消融研究。

![图 5](3DGS_译文图像/figure_05.png)

**图 5：** 我们展示本文方法与以往方法的对比，以及留出测试视角中对应的真值图像。
从上往下依次是 Mip-NeRF360 数据集的 Bicycle、Garden、Stump、Counter 和 Room，Deep Blending 数据集 <sup>[&#91;19&#93;](#ref-19)</sup> 的 Playroom 和 DrJohnson，以及 Tanks&Temples 的 Truck 和 Train。
箭头和局部放大图标出了不易察觉的画质差异。

*图中文字：* Ground Truth 为真值；Ours 为本文方法；其余三列为 Mip-NeRF360、InstantNGP 和 Plenoxels。

**表 1：** 在三个数据集上对本文方法与先前工作进行定量比较。
带剑标 † 的结果直接取自原论文，其余结果由我们的实验得到。

*表 1–3 配色：* 红色、橙色和黄色依次对应原表高亮的第一、第二及第三名。表 1 按原数据集列组分为三个子表。

**Mip-NeRF360**

| 方法 | SSIM ↑ | PSNR ↑ | LPIPS ↓ | 训练用时 | FPS | 参数存储 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plenoxels | 0.626 | 23.08 | 0.463 | 25m49s | 6.79 | 2.1GB |
| INGP-Base | 0.671 | 25.30 | 0.371 | 5m37s | 11.7 | 13MB |
| INGP-Big | 0.699 | 25.59 | 0.331 | 7m30s | 9.43 | 48MB |
| M-NeRF360 | <span style="background-color:#ffcc99;color:#222">0.792†</span> | <span style="background-color:#ff9999;color:#222">27.69†</span> | <span style="background-color:#ffcc99;color:#222">0.237†</span> | 48h | 0.06 | 8.6MB |
| Ours-7K | <span style="background-color:#ffff99;color:#222">0.770</span> | <span style="background-color:#ffff99;color:#222">25.60</span> | <span style="background-color:#ffff99;color:#222">0.279</span> | 6m25s | 160 | 523MB |
| Ours-30K | <span style="background-color:#ff9999;color:#222">0.815</span> | <span style="background-color:#ffcc99;color:#222">27.21</span> | <span style="background-color:#ff9999;color:#222">0.214</span> | 41m33s | 134 | 734MB |

**Tanks&Temples**

| 方法 | SSIM ↑ | PSNR ↑ | LPIPS ↓ | 训练用时 | FPS | 参数存储 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plenoxels | 0.719 | 21.08 | 0.379 | 25m5s | 13.0 | 2.3GB |
| INGP-Base | 0.723 | 21.72 | 0.330 | 5m26s | 17.1 | 13MB |
| INGP-Big | 0.745 | <span style="background-color:#ffff99;color:#222">21.92</span> | 0.305 | 6m59s | 14.4 | 48MB |
| M-NeRF360 | <span style="background-color:#ffff99;color:#222">0.759</span> | <span style="background-color:#ffcc99;color:#222">22.22</span> | <span style="background-color:#ffcc99;color:#222">0.257</span> | 48h | 0.14 | 8.6MB |
| Ours-7K | <span style="background-color:#ffcc99;color:#222">0.767</span> | 21.20 | <span style="background-color:#ffff99;color:#222">0.280</span> | 6m55s | 197 | 270MB |
| Ours-30K | <span style="background-color:#ff9999;color:#222">0.841</span> | <span style="background-color:#ff9999;color:#222">23.14</span> | <span style="background-color:#ff9999;color:#222">0.183</span> | 26m54s | 154 | 411MB |

**Deep Blending**

| 方法 | SSIM ↑ | PSNR ↑ | LPIPS ↓ | 训练用时 | FPS | 参数存储 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plenoxels | 0.795 | 23.06 | 0.510 | 27m49s | 11.2 | 2.7GB |
| INGP-Base | 0.797 | 23.62 | 0.423 | 6m31s | 3.26 | 13MB |
| INGP-Big | 0.817 | 24.96 | 0.390 | 8m | 2.79 | 48MB |
| M-NeRF360 | <span style="background-color:#ffcc99;color:#222">0.901</span> | <span style="background-color:#ffcc99;color:#222">29.40</span> | <span style="background-color:#ffcc99;color:#222">0.245</span> | 48h | 0.09 | 8.6MB |
| Ours-7K | <span style="background-color:#ffff99;color:#222">0.875</span> | <span style="background-color:#ffff99;color:#222">27.78</span> | <span style="background-color:#ffff99;color:#222">0.317</span> | 4m35s | 172 | 386MB |
| Ours-30K | <span style="background-color:#ff9999;color:#222">0.903</span> | <span style="background-color:#ff9999;color:#222">29.41</span> | <span style="background-color:#ff9999;color:#222">0.243</span> | 36m2s | 137 | 676MB |

![图 6](3DGS_译文图像/figure_06.png)

**图 6：** 对于某些场景（上排），即使只训练 7K 次迭代（该场景约 5 分钟），我们的方法也已经相当准确地捕捉到了火车。
训练到 30K 次迭代（约 35 分钟）后，背景伪影显著减少。
对于其他场景（下排），两者差异几乎不可见，7K 次迭代（约 8 分钟）的画质已经很高。

*图中文字：* 7K iterations 和 30K iterations 分别为 7,000 次和 30,000 次迭代。

**表 2：** Synthetic NeRF 的 PSNR 分数，我们从 100K 个随机初始化的点开始训练。
对比方法的指标取自各自的论文。

| 方法 | Mic | Chair | Ship | Materials | Lego | Drums | Ficus | Hotdog | 平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plenoxels | 33.26 | 33.98 | 29.62 | 29.14 | 34.10 | 25.35 | 31.83 | 36.81 | 31.76 |
| INGP-Base | <span style="background-color:#ffcc99;color:#222">36.22</span> | 35.00 | <span style="background-color:#ff9999;color:#222">31.10</span> | <span style="background-color:#ffff99;color:#222">29.78</span> | <span style="background-color:#ff9999;color:#222">36.39</span> | <span style="background-color:#ffff99;color:#222">26.02</span> | <span style="background-color:#ffff99;color:#222">33.51</span> | <span style="background-color:#ffff99;color:#222">37.40</span> | <span style="background-color:#ffff99;color:#222">33.18</span> |
| Mip-NeRF | <span style="background-color:#ff9999;color:#222">36.51</span> | <span style="background-color:#ffff99;color:#222">35.14</span> | 30.41 | <span style="background-color:#ff9999;color:#222">30.71</span> | <span style="background-color:#ffff99;color:#222">35.70</span> | 25.48 | 33.29 | <span style="background-color:#ffcc99;color:#222">37.48</span> | 33.09 |
| Point-NeRF | <span style="background-color:#ffff99;color:#222">35.95</span> | <span style="background-color:#ffcc99;color:#222">35.40</span> | <span style="background-color:#ffcc99;color:#222">30.97</span> | 29.61 | 35.04 | <span style="background-color:#ffcc99;color:#222">26.06</span> | <span style="background-color:#ff9999;color:#222">36.13</span> | 37.30 | <span style="background-color:#ffcc99;color:#222">33.30</span> |
| Ours-30K | 35.36 | <span style="background-color:#ff9999;color:#222">35.83</span> | <span style="background-color:#ffff99;color:#222">30.80</span> | <span style="background-color:#ffcc99;color:#222">30.00</span> | <span style="background-color:#ffcc99;color:#222">35.78</span> | <span style="background-color:#ff9999;color:#222">26.15</span> | <span style="background-color:#ffcc99;color:#222">34.87</span> | <span style="background-color:#ff9999;color:#222">37.72</span> | <span style="background-color:#ff9999;color:#222">33.32</span> |

### 7.1 实现

我们使用 PyTorch 框架以 Python 实现本方法，为光栅化编写了自定义 CUDA 内核，它们扩展了以往的方法 <sup>[&#91;25&#93;](#ref-25)</sup>，并调用 NVIDIA CUB 的排序例程来进行快速基数排序 <sup>[&#91;30&#93;](#ref-30)</sup>。
我们还基于开源 SIBR <sup>[&#91;4&#93;](#ref-4)</sup> 构建了交互式查看器，用于交互浏览。
我们通过该实现测量了所达到的帧率。
源代码与全部数据可以在以下地址获取：[项目主页](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)。

**优化细节。** 为提高稳定性，我们先以较低分辨率对计算进行“预热”。
具体而言，我们以缩小 4 倍的图像分辨率开始优化，在第 250 次和第 500 次迭代后分别进行一次上采样。

在缺少角度信息时，SH 系数的优化较为敏感。
对于典型的“类 NeRF”拍摄，即在中心物体周围的整个半球内拍照观测该物体，优化效果很好。
但如果拍摄遗漏了某些角度区域（例如拍摄场景角落或进行“由内向外”的拍摄 <sup>[&#91;20&#93;](#ref-20)</sup>），优化得到的 SH 零阶分量（即基础色或漫反射色）可能完全错误。
为了解决这个问题，我们开始时只优化零阶分量，此后每 1,000 次迭代引入一阶 SH，直至包含全部 4 阶。

### 7.2 结果与评估

**结果。** 我们在既有数据集中的 13 个真实场景以及 Blender 合成数据集 <sup>[&#91;31&#93;](#ref-31)</sup> 上测试算法。
具体而言，我们使用了 Mip-NeRF360 <sup>[&#91;3&#93;](#ref-3)</sup> 展示的完整场景集（当时 NeRF 渲染画质最先进的工作）、Tanks&Temples 数据集 <sup>[&#91;23&#93;](#ref-23)</sup> 的两个场景，以及 Hedman et al. <sup>[&#91;19&#93;](#ref-19)</sup> 提供的两个场景。
所选场景的拍摄方式差异很大，涵盖有界的室内场景和大规模无界室外环境。
评估中的全部实验使用同一套超参数。
除 Mip-NeRF360（见下文）以外，报告的全部结果都在 A6000 GPU 上获得。

补充材料为部分场景展示了一段沿相机路径渲染的视频，包含距离输入照片视角较远的视角。

**真实场景。** 就画质而言，论文写作时最先进的是 Mip-NeRF360 <sup>[&#91;2&#93;](#ref-2)</sup>。
我们将该方法作为画质基准进行比较。
此外，还与当时两种最新的快速 NeRF 方法进行比较，即 InstantNGP <sup>[&#91;32&#93;](#ref-32)</sup> 和 Plenoxels <sup>[&#91;13&#93;](#ref-13)</sup>。

> **译注：** 原文在此为 Mip-NeRF360 引用了 2021 年发表的 Mip-NeRF <sup>[&#91;2&#93;](#ref-2)</sup>，Mip-NeRF 360 对应 2022 年的条目 <sup>[&#91;3&#93;](#ref-3)</sup>。

我们按照 Mip-NeRF360 建议的方法划分训练集和测试集，每隔 8 张选取一张照片作为测试样本，用文献中最常见的标准指标 PSNR、L-PIPS 和 SSIM 作一致且有意义的比较，结果见表 1。
表中各以往方法的数据都来自我们运行相应作者的代码，唯独 Mip-NeRF360 在其自身数据集上的结果直接摘自原论文，以免混淆当时最先进的结果。
论文插图中的 Mip-NeRF360 结果则由我们自己运行得到，数值见附录 D。
我们还报告了平均训练时间、渲染速度以及储存优化后参数的内存用量。
对于 InstantNGP，我们报告运行 35K 次迭代的基本配置（Base）和原作者建议的一个略大的网络（Big）；对于我们的方法，则报告 7K 和 30K 次迭代的配置。
两种迭代配置的视觉质量差异见图 6。
许多情形下，7K 次迭代的质量已经相当好。

训练时长因数据集而异，因此我们分别报告。
请注意，各数据集的图像分辨率也不同。
项目网站提供所有场景中所有方法（包括本文方法和以往方法）用来计算统计量的测试视图渲染结果。
我们对所有渲染都保留了原生输入分辨率。

表中结果显示，我们完全收敛的模型与当时最先进的 Mip-NeRF360 质量相当，有时略好；请注意，按同等硬件换算，它的平均训练时间为 48 小时[^hardware]，我们则需要 35–45 分钟，而其渲染时间为每帧 10 秒。
训练 5–10 分钟后，我们可达到与 InstantNGP 和 Plenoxels 相当的画质；继续训练还可以达到当时最先进的画质，另外两种快速方法无法通过延长训练达到这一质量。
在 Tanks & Temples 上，我们与基础版 InstantNGP 在相近的训练时间内达到了相似质量（我们约需 7 分钟）。

[^hardware]: 我们在配有 4 块 A100 GPU 的节点上训练 Mip-NeRF360，耗时 12 小时，相当于单张 GPU 上 48 小时；请注意 A100 比 A6000 快。

图 5 还展示了某个留出测试视角下我们与所选以往渲染方法的视觉对比；其中本文方法的结果来自 30K 次训练迭代。
可以看到，有时连 Mip-NeRF360 也留有本文方法能够避免的伪影，例如 Bicycle 与 Stump 中模糊的植被，或 Room 中模糊的墙壁。
我们在补充视频和网页中提供了沿远距离相机路径的对比。
即使从远处看，我们的方法通常也能保留训练视角覆盖充分区域的视觉细节，以往方法并非总能做到。

**有界合成场景。** 除了真实场景，我们也在 Blender 合成数据集 <sup>[&#91;31&#93;](#ref-31)</sup> 上评估本方法。
这些场景的视角覆盖完整、尺寸有限，并且提供精确的相机参数。
在这种情况下，即使随机初始化，我们也能取得当时最先进的结果：在包住场景边界的体积内均匀随机地布置 100K 个高斯，再开始训练。
我们的方法会迅速将它们自动剪枝到约 6–10K 个有效高斯。
经过 30K 次迭代，训练后模型的最终大小约为每场景 200–500K 个高斯。
为了和以往方法的 PSNR 兼容，表 2 报告并比较了在白色背景下得到的分数。
图 10（从左数第二幅）和补充材料给出了示例。
训练后的合成场景渲染速度为 180–300 FPS。

**紧凑性。** 与以前的显式场景表示相比，我们在优化中使用的各向异性高斯可以用更少的参数建模复杂形状。
为展示这一点，我们将本方法与 <sup>[&#91;58&#93;](#ref-58)</sup> 得到的高度紧凑的点模型进行了比较。
我们从该方法通过带前景掩码的空间雕刻所获得的初始点云出发，一直优化到与其报告的 PSNR 持平。
通常这一过程在 2–4 分钟内完成。
约使用其四分之一的点数，我们就能超过其报告的指标，平均模型大小为 3.8 MB，而对方为 9 MB。
在这个实验中，我们采用了与该方法相似的做法，只使用两阶球谐函数。

**表 3：** 消融实验的 PSNR 分数。
在这个实验中，我们手动将每个场景的高分辨率输入图像下采样到其他实验所用的渲染分辨率。
这样可以减少随机伪影，例如 Mip-NeRF360 已预先缩小的输入中由 JPEG 压缩引起的伪影。

| 设置 | Truck-5K | Garden-5K | Bicycle-5K | Truck-30K | Garden-30K | Bicycle-30K | 平均-5K | 平均-30K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Limited-BW | 14.66 | 22.07 | 20.77 | 13.84 | 22.88 | 20.87 | 19.16 | 19.19 |
| Random Init | 16.75 | 20.90 | 19.86 | 18.02 | 22.19 | 21.05 | 19.17 | 20.42 |
| No-Split | 18.31 | 23.98 | 22.21 | 20.59 | 26.11 | 25.02 | 21.50 | 23.90 |
| No-SH | <span style="background-color:#ffff99;color:#222">22.36</span> | 25.22 | <span style="background-color:#ffcc99;color:#222">22.88</span> | <span style="background-color:#ffff99;color:#222">24.39</span> | 26.59 | <span style="background-color:#ffff99;color:#222">25.08</span> | <span style="background-color:#ffff99;color:#222">23.48</span> | <span style="background-color:#ffff99;color:#222">25.35</span> |
| No-Clone | 22.29 | <span style="background-color:#ffcc99;color:#222">25.61</span> | 22.15 | <span style="background-color:#ff9999;color:#222">24.82</span> | <span style="background-color:#ffcc99;color:#222">27.47</span> | <span style="background-color:#ffcc99;color:#222">25.46</span> | 23.35 | <span style="background-color:#ffcc99;color:#222">25.91</span> |
| Isotropic | <span style="background-color:#ffcc99;color:#222">22.40</span> | <span style="background-color:#ffff99;color:#222">25.49</span> | <span style="background-color:#ffff99;color:#222">22.81</span> | 23.89 | <span style="background-color:#ffff99;color:#222">27.00</span> | 24.81 | <span style="background-color:#ffcc99;color:#222">23.56</span> | 25.23 |
| Full | <span style="background-color:#ff9999;color:#222">22.71</span> | <span style="background-color:#ff9999;color:#222">25.82</span> | <span style="background-color:#ff9999;color:#222">23.18</span> | <span style="background-color:#ffcc99;color:#222">24.81</span> | <span style="background-color:#ff9999;color:#222">27.70</span> | <span style="background-color:#ff9999;color:#222">25.65</span> | <span style="background-color:#ff9999;color:#222">23.90</span> | <span style="background-color:#ff9999;color:#222">26.05</span> |

*设置：* Limited-BW 为限制参与反向传播的图元数；Random Init 为随机初始化；No-Split 为禁用拆分；No-SH 为禁用球谐函数；No-Clone 为禁用克隆；Isotropic 为使用各向同性协方差；Full 为完整方法。

### 7.3 消融研究

我们分别考察方法的各项贡献与算法选择，并设计了一组实验来衡量其影响。
具体测试的方面包括 SfM 初始化、增密策略、各向异性协方差、允许不限数量的泼溅图元接收梯度以及球谐函数的使用。
每项选择的定量影响汇总于表 3。

**从 SfM 初始化。** 我们还评估了从 SfM 点云初始化 3D 高斯的重要性。
在这项消融中，我们在一个立方体中均匀采样，立方体尺寸为输入相机包围盒范围的三倍。
我们发现，即使没有 SfM 点，方法也仍有相对较好的表现，未完全失败。
画质主要在背景中有所下降，见图 7。
在训练视角覆盖较差的区域，随机初始化似乎还会留下更多无法通过优化消除的漂浮伪影。
但在 NeRF 合成数据集上没有这种现象，因为它没有背景，而且输入相机提供了充分的约束（见前文）。

![图 7](3DGS_译文图像/figure_07.png)

**图 7：** 用 SfM 点初始化有帮助。
上排使用随机点云初始化。
下排使用 SfM 点初始化。

*图中文字：* Random 为随机初始化；SfM 为使用 SfM 点初始化。

**增密。** 接着，我们评估第 5 节所述的两种增密方法，即克隆和拆分策略。
我们分别禁用其中一种方法，保留其余做法继续优化。
结果表明，拆分较大的高斯对于获得良好的背景重建很重要，如图 8 所示；对小高斯执行克隆而非拆分则可以获得更好的、更快的收敛，特别是在场景中存在细小结构时。

![图 8](3DGS_译文图像/figure_08.png)

**图 8：** 对增密策略中“克隆”和“拆分”两种情形进行消融（第 5 节）。

*图中文字：* No Split-5k 为禁用拆分、运行 5,000 次迭代；No Clone-5k 为禁用克隆、运行 5,000 次迭代；Full-5k 为使用完整方法、运行 5,000 次迭代。

**接收梯度的泼溅图元深度复杂度无上限。** 我们评估了 Pulsar <sup>[&#91;27&#93;](#ref-27)</sup> 所建议的做法，即只对最前方的 $N$ 个点计算梯度，看看能否在维持画质的同时提高速度。
在该测试中，我们选择 $N=10$，这是 Pulsar 默认值的两倍，但梯度计算的近似误差过大，造成优化不稳定。
在 Truck 场景中，PSNR 下降了 11 dB（见表 3 的 Limited-BW）；Garden 场景的视觉结果见图 9。

![图 9](3DGS_译文图像/figure_09.png)

**图 9：** 限制可以接收梯度的点的数量会显著影响视觉质量。
左：最多允许 10 个高斯接收梯度。
右：本文的完整方法。

*图中文字：* 原图无额外文字。

**各向异性协方差。** 我们的一项重要算法选择是优化 3D 高斯的完整协方差矩阵。
为了展示这一选择的作用，我们做了一项消融，优化一个控制 3D 高斯三轴半径的标量，以去掉各向异性。
这一优化的可视化结果见图 10。
我们观察到，各向异性显著提高了 3D 高斯与表面对齐的能力，从而在点数相同的情况下获得了高得多的渲染质量。

![图 10](3DGS_译文图像/figure_10.png)

**图 10：** 我们分别关闭和启用高斯各向异性来训练场景。
各向异性体积泼溅图元能够建模细小结构，对视觉质量影响显著。
为方便说明，在 Ficus 上，两种配置均限制为最多 5K 个高斯。

*图中文字：* Ground Truth 为真值；Full 为完整方法；Isotropic 为各向同性。

**球谐函数。** 最后，球谐函数的使用补偿了与视角相关的效应，因此提高了整体 PSNR（表 3）。

### 7.4 局限性

我们的方法也有局限。
当场景中的区域缺乏充分观测时，会出现伪影；其他方法在这些区域也有困难（例如图 11 的 Mip-NeRF360）。
尽管各向异性高斯具有上述诸多优点，我们的方法仍可能生成细长的伪影或斑驳的高斯（见图 12），以往方法在这些情况下同样表现不佳。

当优化生成较大的高斯时，偶尔会发生图元突然显现或消失的伪影，这往往出现在外观随视角变化的区域。
造成这类突跳伪影的原因之一是光栅化器利用保护带直接剔除高斯。
采用依据更充分的剔除方法可减轻这些伪影。
另一个因素是我们的可见性算法较为简单，可能导致高斯突然切换深度顺序和混合顺序。
可以通过抗锯齿解决这一问题，我们将其留作未来工作。
此外，目前我们没有在优化中使用正则化；引入正则化有助于改善未观测区域和突跳伪影。

虽然我们在整个评估中使用相同的超参数，但早期实验表明，在非常大的场景（例如城市数据集）中，可能需要降低位置的学习率才能收敛。

尽管相较于以往的点方法，我们的表示十分紧凑，但内存消耗显著高于基于 NeRF 的方案。
训练大场景时，我们未经优化的原型峰值显存用量可能超过 20 GB。
不过，如果仔细地用底层实现优化逻辑（类似 InstantNGP），则有望大幅降低这一数值。
渲染训练好的场景时，需要足够的显存储存完整模型（大型场景需数百 MB），光栅化器还额外需要 30–500 MB，具体取决于场景大小和图像分辨率。
我们注意到，本方法的内存用量有许多可进一步降低之处。
点云压缩是一个研究充分的领域 <sup>[&#91;10&#93;](#ref-10)</sup>，值得研究怎样将这类方法用于我们的表示。

![图 11](3DGS_译文图像/figure_11.png)

**图 11：** 失败伪影的对比。
Mip-NeRF360 有漂浮伪影和颗粒感（左图前景），而我们的方法会产生粗大的各向异性高斯，造成画面细节不足（右图背景）。
场景为 Train。

*图中文字：* 原图无额外图例。

![图 12](3DGS_译文图像/figure_12.png)

**图 12：** 在与训练视角重叠很少的视角中，本文方法可能产生伪影（右）。
在这些情况下，Mip-NeRF360 同样有伪影（左）。
场景为 DrJohnson。

*图中文字：* 原图无额外图例。

## 8 讨论与结论

我们提出了第一种真正能够在多种场景及拍摄方式下进行高质量、实时辐射场渲染的方法，训练时间仍可与此前最快的方法相比。

我们选择 3D 高斯作为图元，保留了体积渲染有利于优化的特性，也能直接进行快速的泼溅光栅化。
与当时广泛接受的观点不同，我们的工作表明，快速且高质量的辐射场训练并不严格要求连续表示。

我们为了便于他人使用而基于 PyTorch 实现此方案，大部分（约 80%）训练时间花在 Python 代码上。
只有光栅化例程用经过优化的 CUDA 内核实现。
我们预计，像 InstantNGP <sup>[&#91;32&#93;](#ref-32)</sup> 那样把其余优化过程全部移植到 CUDA，可使对性能有较高要求的应用进一步获得显著加速。

我们也展示了基于实时渲染原理设计方法的重要性，这使我们能够充分利用 GPU 的处理能力以及软件光栅化流水线架构的速度。
这些设计选择对训练和实时渲染性能都至关重要，使我们比先前采用体积光线步进的方法更有性能优势。

我们也想进一步研究能否使用这些高斯为拍摄后的场景重建网格。
考虑到网格的广泛使用，这既具有实际意义，也会帮助我们更准确地理解本方法在体积表示和表面表示所构成的连续谱中的位置。

总之，我们提出了第一个实时辐射场渲染方案，渲染质量媲美此前代价较高的最佳方法，训练时间可与当时最快的方案相比。

## 致谢

本研究由 ERC Advanced Grant FUNGRAPH 第 788065 号资助，网址为 [fungraph.inria.fr](http://fungraph.inria.fr)。
作者感谢 Adobe 的慷慨捐助、Université Côte d’Azur 提供的 OPAL 基础设施，以及 GENCI–IDRIS 提供的高性能计算资源（资助编号 2022-AD011013409）。
作者感谢匿名评审给出的宝贵反馈，感谢 P. Hedman 和 A. Tewari 校阅早期稿件，也感谢 T. Müller、A. Yu 和 S. Fridovich-Keil 协助完成对比实验。

## 参考文献

<a id="ref-1"></a>[1] Kara-Ali Aliev, Artem Sevastopolsky, Maria Kolos, Dmitry Ulyanov, and Victor Lempitsky. 2020. Neural Point-Based Graphics. In Computer Vision – ECCV 2020: 16th European Conference, Glasgow, UK, August 23–28, 2020, Proceedings, Part XXII. 696– 712.

<a id="ref-2"></a>[2] Jonathan T Barron, Ben Mildenhall, Matthew Tancik, Peter Hedman, Ricardo Martin-Brualla, and Pratul P Srinivasan. 2021. Mip-nerf: A multiscale representation for anti-aliasing neural radiance fields. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 5855–5864.

<a id="ref-3"></a>[3] Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan, and Peter Hedman. 2022. Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields. CVPR (2022).

<a id="ref-4"></a>[4] Sebastien Bonopera, Jerome Esnault, Siddhant Prakash, Simon Rodriguez, Theo Thonat, Mehdi Benadel, Gaurav Chaurasia, Julien Philip, and George Drettakis. 2020. sibr: A System for Image Based Rendering. <https://gitlab.inria.fr/sibr/sibr_core>

<a id="ref-5"></a>[5] Mario Botsch, Alexander Hornung, Matthias Zwicker, and Leif Kobbelt. 2005. High-Quality Surface Splatting on Today’s GPUs. In Proceedings of the Second Eurographics / IEEE VGTC Conference on Point-Based Graphics (New York, USA) (SPBG’05). Eurographics Association, Goslar, DEU, 17–24.

<a id="ref-6"></a>[6] Chris Buehler, Michael Bosse, Leonard McMillan, Steven Gortler, and Michael Cohen. 2001. Unstructured lumigraph rendering. In Proc. SIGGRAPH.

<a id="ref-7"></a>[7] Gaurav Chaurasia, Sylvain Duchene, Olga Sorkine-Hornung, and George Drettakis. 2013. Depth synthesis and local warps for plausible image-based navigation. ACM Transactions on Graphics (TOG) 32, 3 (2013), 1–12.

<a id="ref-8"></a>[8] Anpei Chen, Zexiang Xu, Andreas Geiger, Jingyi Yu, and Hao Su. 2022b. TensoRF: Tensorial Radiance Fields. In European Conference on Computer Vision (ECCV).

<a id="ref-9"></a>[9] Zhiqin Chen, Thomas Funkhouser, Peter Hedman, and Andrea Tagliasacchi. 2022a. MobileNeRF: Exploiting the Polygon Rasterization Pipeline for Efficient Neural Field Rendering on Mobile Architectures. arXiv preprint arXiv:2208.00277 (2022).

<a id="ref-10"></a>[10] Ricardo L De Queiroz and Philip A Chou. 2016. Compression of 3D point clouds using a region-adaptive hierarchical transform. IEEE Transactions on Image Processing 25, 8 (2016), 3947–3956.

<a id="ref-11"></a>[11] Martin Eisemann, Bert De Decker, Marcus Magnor, Philippe Bekaert, Edilson De Aguiar, Naveed Ahmed, Christian Theobalt, and Anita Sellent. 2008. Floating textures. In Computer graphics forum, Vol. 27. Wiley Online Library, 409–418.

<a id="ref-12"></a>[12] John Flynn, Ivan Neulander, James Philbin, and Noah Snavely. 2016. Deepstereo: Learning to predict new views from the world’s imagery. In CVPR.

<a id="ref-13"></a>[13] Fridovich-Keil and Yu, Matthew Tancik, Qinhong Chen, Benjamin Recht, and Angjoo Kanazawa. 2022. Plenoxels: Radiance Fields without Neural Networks. In CVPR.

<a id="ref-14"></a>[14] Stephan J. Garbin, Marek Kowalski, Matthew Johnson, Jamie Shotton, and Julien Valentin. 2021. FastNeRF: High-Fidelity Neural Rendering at 200FPS. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 14346–14355.

<a id="ref-15"></a>[15] Michael Goesele, Noah Snavely, Brian Curless, Hugues Hoppe, and Steven M Seitz. 2007. Multi-view stereo for community photo collections. In ICCV.

<a id="ref-16"></a>[16] Steven J Gortler, Radek Grzeszczuk, Richard Szeliski, and Michael F Cohen. 1996. The lumigraph. In Proceedings of the 23rd annual conference on Computer graphics and interactive techniques. 43–54.

<a id="ref-17"></a>[17] Markus Gross and Hanspeter (Eds) Pfister. 2011. Point-based graphics. Elsevier.

<a id="ref-18"></a>[18] Jeff P. Grossman and William J. Dally. 1998. Point Sample Rendering. In Rendering Techniques.

<a id="ref-19"></a>[19] Peter Hedman, Julien Philip, True Price, Jan-Michael Frahm, George Drettakis, and Gabriel Brostow. 2018. Deep blending for free-viewpoint image-based rendering. ACM Trans. on Graphics (TOG) 37, 6 (2018).

<a id="ref-20"></a>[20] Peter Hedman, Tobias Ritschel, George Drettakis, and Gabriel Brostow. 2016. Scalable Inside-Out Image-Based Rendering. ACM Transactions on Graphics (SIGGRAPH Asia Conference Proceedings) 35, 6 (December 2016). <http://www-sop.inria.fr/reves/Basilic/2016/HRDB16>

<a id="ref-21"></a>[21] Peter Hedman, Pratul P. Srinivasan, Ben Mildenhall, Jonathan T. Barron, and Paul Debevec. 2021. Baking Neural Radiance Fields for Real-Time View Synthesis. ICCV (2021).

<a id="ref-22"></a>[22] Philipp Henzler, Niloy J Mitra, and Tobias Ritschel. 2019. Escaping plato’s cave: 3d shape from adversarial rendering. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 9984–9993.

<a id="ref-23"></a>[23] Arno Knapitsch, Jaesik Park, Qian-Yi Zhou, and Vladlen Koltun. 2017. Tanks and temples: Benchmarking large-scale scene reconstruction. ACM Transactions on Graphics (ToG) 36, 4 (2017), 1–13.

<a id="ref-24"></a>[24] Georgios Kopanas, Thomas Leimkühler, Gilles Rainer, Clément Jambon, and George Drettakis. 2022. Neural Point Catacaustics for Novel-View Synthesis of Reflections. ACM Transactions on Graphics (SIGGRAPH Asia Conference Proceedings) 41, 6 (2022), 201. <http://www-sop.inria.fr/reves/Basilic/2022/KLRJD22>

<a id="ref-25"></a>[25] Georgios Kopanas, Julien Philip, Thomas Leimkühler, and George Drettakis. 2021. Point-Based Neural Rendering with Per-View Optimization. Computer Graphics Forum 40, 4 (2021), 29–43. <https://doi.org/10.1111/cgf.14339>

<a id="ref-26"></a>[26] Samuli Laine and Tero Karras. 2011. High-performance software rasterization on GPUs. In Proceedings of the ACM SIGGRAPH Symposium on High Performance Graphics. 79–88.

<a id="ref-27"></a>[27] Christoph Lassner and Michael Zollhofer. 2021. Pulsar: Efficient Sphere-Based Neural Rendering. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 1440–1449.

<a id="ref-28"></a>[28] Marc Levoy and Pat Hanrahan. 1996. Light field rendering. In Proceedings of the 23rd annual conference on Computer graphics and interactive techniques. 31–42.

<a id="ref-29"></a>[29] Stephen Lombardi, Tomas Simon, Gabriel Schwartz, Michael Zollhoefer, Yaser Sheikh, and Jason Saragih. 2021. Mixture of volumetric primitives for efficient neural rendering. ACM Transactions on Graphics (TOG) 40, 4 (2021), 1–13.

<a id="ref-30"></a>[30] Duane G Merrill and Andrew S Grimshaw. 2010. Revisiting sorting for GPGPU stream architectures. In Proceedings of the 19th international conference on Parallel architectures and compilation techniques. 545–546.

<a id="ref-31"></a>[31] Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, and Ren Ng. 2020. NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. In ECCV.

<a id="ref-32"></a>[32] Thomas Müller, Alex Evans, Christoph Schied, and Alexander Keller. 2022. Instant Neural Graphics Primitives with a Multiresolution Hash Encoding. ACM Trans. Graph. 41, 4, Article 102 (July 2022), 15 pages. <https://doi.org/10.1145/3528223.3530127>

<a id="ref-33"></a>[33] Eric Penner and Li Zhang. 2017. Soft 3D reconstruction for view synthesis. ACM Transactions on Graphics (TOG) 36, 6 (2017), 1–11.

<a id="ref-34"></a>[34] Hanspeter Pfister, Matthias Zwicker, Jeroen van Baar, and Markus Gross. 2000. Surfels: Surface Elements as Rendering Primitives. In Proceedings of the 27th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH ’00). ACM Press/Addison-Wesley Publishing Co., USA, 335–342. <https://doi.org/10.1145/344779.344936>

<a id="ref-35"></a>[35] Christian Reiser, Songyou Peng, Yiyi Liao, and Andreas Geiger. 2021. KiloNeRF: Speeding up Neural Radiance Fields with Thousands of Tiny MLPs. In International Conference on Computer Vision (ICCV).

<a id="ref-36"></a>[36] Liu Ren, Hanspeter Pfister, and Matthias Zwicker. 2002. Object Space EWA Surface Splatting: A Hardware Accelerated Approach to High Quality Point Rendering. Computer Graphics Forum 21 (2002).

<a id="ref-37"></a>[37] Helge Rhodin, Nadia Robertini, Christian Richardt, Hans-Peter Seidel, and Christian Theobalt. 2015. A versatile scene model with differentiable visibility applied to generative pose estimation. In Proceedings of the IEEE International Conference on Computer Vision. 765–773.

<a id="ref-38"></a>[38] Gernot Riegler and Vladlen Koltun. 2020. Free view synthesis. In European Conference on Computer Vision. Springer, 623–640.

<a id="ref-39"></a>[39] Darius Rückert, Linus Franke, and Marc Stamminger. 2022. ADOP: Approximate Differentiable One-Pixel Point Rendering. ACM Trans. Graph. 41, 4, Article 99 (jul 2022), 14 pages. <https://doi.org/10.1145/3528223.3530122>

<a id="ref-40"></a>[40] Miguel Sainz and Renato Pajarola. 2004. Point-based rendering techniques. Computers and Graphics 28, 6 (2004), 869–879. <https://doi.org/10.1016/j.cag.2004.08.014>

<a id="ref-41"></a>[41] Johannes Lutz Schönberger and Jan-Michael Frahm. 2016. Structure-from-Motion Revisited. In Conference on Computer Vision and Pattern Recognition (CVPR).

<a id="ref-42"></a>[42] Markus Schütz, Bernhard Kerbl, and Michael Wimmer. 2022. Software Rasterization of 2 Billion Points in Real Time. Proc. ACM Comput. Graph. Interact. Tech. 5, 3, Article 24 (jul 2022), 17 pages. <https://doi.org/10.1145/3543863>

<a id="ref-43"></a>[43] Vincent Sitzmann, Justus Thies, Felix Heide, Matthias Nießner, Gordon Wetzstein, and Michael Zollhofer. 2019. Deepvoxels: Learning persistent 3d feature embeddings. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2437–2446.

<a id="ref-44"></a>[44] Noah Snavely, Steven M Seitz, and Richard Szeliski. 2006. Photo tourism: exploring photo collections in 3D. In Proc. SIGGRAPH.

<a id="ref-45"></a>[45] Carsten Stoll, Nils Hasler, Juergen Gall, Hans-Peter Seidel, and Christian Theobalt. 2011. Fast articulated motion tracking using a sums of gaussians body model. In 2011 International Conference on Computer Vision. IEEE, 951–958.

<a id="ref-46"></a>[46] Cheng Sun, Min Sun, and Hwann-Tzong Chen. 2022. Direct Voxel Grid Optimization: Super-fast Convergence for Radiance Fields Reconstruction. In CVPR.

<a id="ref-47"></a>[47] Towaki Takikawa, Alex Evans, Jonathan Tremblay, Thomas Müller, Morgan McGuire, Alec Jacobson, and Sanja Fidler. 2022. Variable bitrate neural fields. In ACM SIGGRAPH 2022 Conference Proceedings. 1–9.

<a id="ref-48"></a>[48] Towaki Takikawa, Joey Litalien, Kangxue Yin, Karsten Kreis, Charles Loop, Derek Nowrouzezahrai, Alec Jacobson, Morgan McGuire, and Sanja Fidler. 2021. Neural Geometric Level of Detail: Real-time Rendering with Implicit 3D Shapes. (2021).

<a id="ref-49"></a>[49] Ayush Tewari, Justus Thies, Ben Mildenhall, Pratul Srinivasan, Edgar Tretschk, W Yifan, Christoph Lassner, Vincent Sitzmann, Ricardo Martin-Brualla, Stephen Lombardi, et al. 2022. Advances in neural rendering. In Computer Graphics Forum, Vol. 41. Wiley Online Library, 703–735.

<a id="ref-50"></a>[50] Justus Thies, Michael Zollhöfer, and Matthias Nießner. 2019. Deferred neural rendering: Image synthesis using neural textures. ACM Transactions on Graphics (TOG) 38, 4 (2019), 1–12.

<a id="ref-51"></a>[51] Angtian Wang, Peng Wang, Jian Sun, Adam Kortylewski, and Alan Yuille. 2023. VoGE: A Differentiable Volume Renderer using Gaussian Ellipsoids for Analysis-by-Synthesis. In The Eleventh International Conference on Learning Representations. <https://openreview.net/forum?id=AdPJb9cud_Y>

<a id="ref-52"></a>[52] Olivia Wiles, Georgia Gkioxari, Richard Szeliski, and Justin Johnson. 2020. Synsin: End-to-end view synthesis from a single image. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 7467–7477.

<a id="ref-53"></a>[53] Xiuchao Wu, Jiamin Xu, Zihan Zhu, Hujun Bao, Qixing Huang, James Tompkin, and Weiwei Xu. 2022. Scalable Neural Indoor Scene Rendering. ACM Transactions on Graphics (TOG) (2022).

<a id="ref-54"></a>[54] Yiheng Xie, Towaki Takikawa, Shunsuke Saito, Or Litany, Shiqin Yan, Numair Khan, Federico Tombari, James Tompkin, Vincent Sitzmann, and Srinath Sridhar. 2022. Neural fields in visual computing and beyond. In Computer Graphics Forum, Vol. 41. Wiley Online Library, 641–676.

<a id="ref-55"></a>[55] Qiangeng Xu, Zexiang Xu, Julien Philip, Sai Bi, Zhixin Shu, Kalyan Sunkavalli, and Ulrich Neumann. 2022. Point-nerf: Point-based neural radiance fields. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 5438–5448.

<a id="ref-56"></a>[56] Wang Yifan, Felice Serena, Shihao Wu, Cengiz Öztireli, and Olga Sorkine-Hornung. 2019. Differentiable surface splatting for point-based geometry processing. ACM Transactions on Graphics (TOG) 38, 6 (2019), 1–14.

<a id="ref-57"></a>[57] Alex Yu, Ruilong Li, Matthew Tancik, Hao Li, Ren Ng, and Angjoo Kanazawa. 2021. PlenOctrees for Real-time Rendering of Neural Radiance Fields. In ICCV.

<a id="ref-58"></a>[58] Qiang Zhang, Seung-Hwan Baek, Szymon Rusinkiewicz, and Felix Heide. 2022. Differentiable Point-Based Radiance Fields for Efficient View Synthesis. In SIGGRAPH Asia 2022 Conference Papers (Daegu, Republic of Korea) (SA ’22). Association for Computing Machinery, New York, NY, USA, Article 7, 12 pages. <https://doi.org/10.1145/3550469.3555413>

<a id="ref-59"></a>[59] Tinghui Zhou, Shubham Tulsiani, Weilun Sun, Jitendra Malik, and Alexei A Efros. 2016. View synthesis by appearance flow. In European conference on computer vision. Springer, 286–301.

<a id="ref-60"></a>[60] Matthias Zwicker, Hanspeter Pfister, Jeroen Van Baar, and Markus Gross. 2001a. EWA volume splatting. In Proceedings Visualization, 2001. VIS’01. IEEE, 29–538.

<a id="ref-61"></a>[61] Matthias Zwicker, Hanspeter Pfister, Jeroen van Baar, and Markus Gross. 2001b. Surface Splatting. In Proceedings of the 28th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH ’01). Association for Computing Machinery, New York, NY, USA, 371–378. <https://doi.org/10.1145/383259.383300>

## 附录 A 梯度计算细节

回顾一下，$\Sigma$ 和 $\Sigma'$ 分别是高斯在世界空间和观察空间中的协方差矩阵，$q$ 表示旋转，$s$ 表示缩放，$W$ 是观察变换，$J$ 是投影变换的仿射近似的雅可比矩阵。
应用链式法则，可以求出对缩放和旋转的导数：

$$
\frac{d\Sigma'}{ds}=\frac{d\Sigma'}{d\Sigma}\frac{d\Sigma}{ds}
\tag{8}
$$

以及

$$
\frac{d\Sigma'}{dq}=\frac{d\Sigma'}{d\Sigma}\frac{d\Sigma}{dq}
\tag{9}
$$

令 $U=JW$，把 $\Sigma'$ 取为 $U\Sigma U^T$ 左上角的（对称）$2\times2$ 矩阵，以此简化式（5），并用下标表示矩阵元素，可以得到偏导数

$$
\frac{\partial\Sigma'}{\partial\Sigma_{ij}}=
\begin{pmatrix}
U_{1,i}U_{1,j} & U_{1,i}U_{2,j}\\
U_{1,j}U_{2,i} & U_{2,i}U_{2,j}
\end{pmatrix}.
$$

接下来，我们求导数 $\frac{d\Sigma}{ds}$ 和 $\frac{d\Sigma}{dq}$。
由于 $\Sigma=RSS^TR^T$，可以计算 $M=RS$，将其改写为 $\Sigma=MM^T$。
于是可以写成 $\frac{d\Sigma}{ds}=\frac{d\Sigma}{dM}\frac{dM}{ds}$ 和 $\frac{d\Sigma}{dq}=\frac{d\Sigma}{dM}\frac{dM}{dq}$。
协方差矩阵 $\Sigma$（及其梯度）是对称的，因此两者共有的第一部分可简写为 $\frac{d\Sigma}{dM}=2M^T$。
对于缩放，还有

$$
\frac{\partial M_{i,j}}{\partial s_k}=
\begin{cases}
R_{i,k} & \text{若 }j=k,\\
0 & \text{其他情况}.
\end{cases}
$$

为了推导旋转的梯度，我们回顾如何将实部为 $q_r$、虚部为 $q_i,q_j,q_k$ 的单位四元数 $q$ 转换为旋转矩阵 $R$：

$$
R(q)=2
\begin{pmatrix}
\frac12-(q_j^2+q_k^2) & (q_iq_j-q_rq_k) & (q_iq_k+q_rq_j)\\
(q_iq_j+q_rq_k) & \frac12-(q_i^2+q_k^2) & (q_jq_k-q_rq_i)\\
(q_iq_k-q_rq_j) & (q_jq_k+q_rq_i) & \frac12-(q_i^2+q_j^2)
\end{pmatrix}
\tag{10}
$$

由此得到 $q$ 各分量的下列梯度：

$$
\begin{aligned}
\frac{\partial M}{\partial q_r}
&=2\begin{pmatrix}
0 & -s_yq_k & s_zq_j\\
s_xq_k & 0 & -s_zq_i\\
-s_xq_j & s_yq_i & 0
\end{pmatrix},
&
\frac{\partial M}{\partial q_i}
&=2\begin{pmatrix}
0 & s_yq_j & s_zq_k\\
s_xq_j & -2s_yq_i & -s_zq_r\\
s_xq_k & s_yq_r & -2s_zq_i
\end{pmatrix}
\\[1em]
\frac{\partial M}{\partial q_j}
&=2\begin{pmatrix}
-2s_xq_j & s_yq_i & s_zq_r\\
s_xq_i & 0 & s_zq_k\\
-s_xq_r & s_yq_k & -2s_zq_j
\end{pmatrix},
&
\frac{\partial M}{\partial q_k}
&=2\begin{pmatrix}
-2s_xq_k & -s_yq_r & s_zq_i\\
s_xq_r & -2s_yq_k & s_zq_j\\
s_xq_i & s_yq_j & 0
\end{pmatrix}
\end{aligned}
\tag{11}
$$

四元数归一化的梯度可以直接推导。

## 附录 B 优化与增密算法

我们的优化和增密算法汇总于算法 1。

**算法 1：** 优化与增密

```text
w, h：训练图像的宽度和高度
M ← SfM 点                                  ▷ 位置
S, C, A ← InitAttributes()                  ▷ 协方差、颜色、不透明度
i ← 0                                       ▷ 迭代计数
while 尚未收敛 do
    V, Î ← SampleTrainingView()              ▷ 相机 V 和图像
    I ← Rasterize(M, S, C, A, V)              ▷ 算法 2
    L ← Loss(I, Î)                           ▷ 损失
    M, S, C, A ← Adam(∇L)                   ▷ 反向传播并更新
    if IsRefinementIteration(i) then
        for (M, S, C, A) 中的所有高斯 (μ, Σ, c, α) do
            if α < ε or IsTooLarge(μ, Σ) then   ▷ 剪枝
                RemoveGaussian()
            end if
            if ∇ₚL > τₚ then                    ▷ 增密
                if ‖S‖ > τ_S then               ▷ 过度重建
                    SplitGaussian(μ, Σ, c, α)
                else                           ▷ 重建不足
                    CloneGaussian(μ, Σ, c, α)
                end if
            end if
        end for
    end if
    i ← i + 1
end while
```

## 附录 C 光栅化器细节

**排序。** 我们的设计假设有大量小型泼溅图元，因此在每帧开始时用一次基数排序将图元排序。
我们把屏幕分成 $16\times 16$ 像素的图块（或称分箱）。
每个泼溅图元在与之重叠的每个 $16\times16$ 图块中创建一个实例，从而为各图块建立图元列表。
这会适度增加要处理的高斯数量，不过，控制流更简单，且经过优化的 GPU 基数排序 <sup>[&#91;30&#93;](#ref-30)</sup> 并行度很高，抵消了这项开销。
我们为每个泼溅图元实例分配一个最多 64 位的键，低 32 位编码投影深度，高位编码与之重叠的图块索引。
索引所占位数取决于当前分辨率下的图块数量。
因此，用一次基数排序即可并行确定所有泼溅图元的深度顺序。
排序完成后，通过确定已排序数组中图块 ID 相同的各段的起点和终点，我们可以高效地生成待处理的逐图块高斯列表。
这一过程是并行的，为数组的每个 64 位元素启动一个线程，将其高 32 位与两个相邻元素的高 32 位进行比较。
相较于 <sup>[&#91;27&#93;](#ref-27)</sup>，我们的光栅化完全消除了对图元的串行处理步骤，并为前向传播生成了更紧凑的逐图块遍历列表。
算法 2 给出了光栅化方法的流程概览。

**算法 2：** 3D 高斯的 GPU 软件光栅化

```text
w, h：待光栅化图像的宽度和高度
M, S：世界空间中高斯的均值与协方差
C, A：高斯的颜色与不透明度
V：当前相机的视图配置

function Rasterize(w, h, M, S, C, A, V)
    CullGaussian(p, V)                       ▷ 视锥体剔除
    M′, S′ ← ScreenspaceGaussians(M, S, V)   ▷ 变换
    T ← CreateTiles(w, h)
    L, K ← DuplicateWithKeys(M′, T)          ▷ 索引与键
    SortByKeys(K, L)                         ▷ 全局排序
    R ← IdentifyTileRanges(T, K)
    I ← 0                                   ▷ 初始化画布
    for I 中的所有图块 t do
        for t 中的所有像素 i do
            r ← GetTileRange(R, t)
            I[i] ← BlendInOrder(i, L, r, K, M′, S′, C, A)
        end for
    end for
    return I
end function
```

> **译注：** 算法 1 对 `Rasterize` 的调用在原文中未列出图像尺寸，而算法 2 的签名包含 $w,h$。算法 2 中的 `CullGaussian(p, V)` 也沿用原文的 $p$，该算法未单独定义该变量。

**数值稳定性。** 在反向传播中，我们从前向传播的累积不透明度出发，反复除以每个高斯的 $\alpha$，重建梯度计算所需的中间不透明度。
直接实现这一过程容易发生数值不稳定，例如除以零。
为此，我们在前向和反向传播中都跳过 $\alpha<\epsilon$（取 $\epsilon=1/255$）的混合更新，同时将 $\alpha$ 的上限截断为 0.99。
最后，在前向光栅化纳入某个高斯之前，先计算把它计入后将得到的累积不透明度，并在该值可能超过 0.9999 前停止从前向后的混合。

## 附录 D 逐场景误差指标

表 4–9 列出了我们评估的所有方法和真实场景收集到的各项误差指标。
我们同时列出了摘自原论文的 Mip-NeRF360 数值和我们为生成论文插图而运行所得的数值；后一组在 Mip-NeRF360 全部场景上的平均值为 PSNR 27.58、SSIM 0.790 和 LPIPS 0.240。

**表 4：** Mip-NeRF360 场景的 SSIM 分数。
† 表示摘自原论文。

| 方法 | bicycle | flowers | garden | stump | treehill | room | counter | kitchen | bonsai |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plenoxels | 0.496 | 0.431 | 0.6063 | 0.523 | 0.509 | 0.8417 | 0.759 | 0.648 | 0.814 |
| INGP-Base | 0.491 | 0.450 | 0.649 | 0.574 | 0.518 | 0.855 | 0.798 | 0.818 | 0.890 |
| INGP-Big | 0.512 | 0.486 | 0.701 | 0.594 | 0.542 | 0.871 | 0.817 | 0.858 | 0.906 |
| Mip-NeRF360† | 0.685 | 0.583 | 0.813 | 0.744 | 0.632 | 0.913 | 0.894 | 0.920 | **0.941** |
| Mip-NeRF360 | 0.685 | 0.584 | 0.809 | 0.745 | 0.631 | 0.910 | 0.892 | 0.917 | 0.938 |
| Ours-7k | 0.675 | 0.525 | 0.836 | 0.728 | 0.598 | 0.884 | 0.873 | 0.900 | 0.910 |
| Ours-30k | **0.771** | **0.605** | **0.868** | **0.775** | **0.638** | **0.914** | **0.905** | **0.922** | 0.938 |

**表 5：** Mip-NeRF360 场景的 PSNR 分数。
† 表示摘自原论文。

| 方法 | bicycle | flowers | garden | stump | treehill | room | counter | kitchen | bonsai |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plenoxels | 21.912 | 20.097 | 23.4947 | 20.661 | 22.248 | 27.594 | 23.624 | 23.420 | 24.669 |
| INGP-Base | 22.193 | 20.348 | 24.599 | 23.626 | 22.364 | 29.269 | 26.439 | 28.548 | 30.337 |
| INGP-Big | 22.171 | 20.652 | 25.069 | 23.466 | 22.373 | 29.690 | 26.691 | 29.479 | 30.685 |
| Mip-NeRF360† | 24.37 | **21.73** | 26.98 | 26.40 | 22.87 | **31.63** | **29.55** | **32.23** | **33.46** |
| Mip-NeRF360 | 24.305 | 21.649 | 26.875 | 26.175 | **22.929** | 31.467 | 29.447 | 31.989 | 33.397 |
| Ours-7k | 23.604 | 20.515 | 26.245 | 25.709 | 22.085 | 28.139 | 26.705 | 28.546 | 28.850 |
| Ours-30k | **25.246** | 21.520 | **27.410** | **26.550** | 22.490 | 30.632 | 28.700 | 30.317 | 31.980 |

**表 6：** Mip-NeRF360 场景的 LPIPS 分数。
† 表示摘自原论文。

| 方法 | bicycle | flowers | garden | stump | treehill | room | counter | kitchen | bonsai |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plenoxels | 0.506 | 0.521 | 0.3864 | 0.503 | 0.540 | 0.4186 | 0.441 | 0.447 | 0.398 |
| INGP-Base | 0.487 | 0.481 | 0.312 | 0.450 | 0.489 | 0.301 | 0.342 | 0.254 | 0.227 |
| INGP-Big | 0.446 | 0.441 | 0.257 | 0.421 | 0.450 | 0.261 | 0.306 | 0.195 | 0.205 |
| Mip-NeRF360† | 0.301 | 0.344 | 0.170 | 0.261 | 0.339 | **0.211** | **0.204** | **0.127** | **0.176** |
| Mip-NeRF360 | 0.305 | 0.346 | 0.171 | 0.265 | 0.347 | 0.213 | 0.207 | 0.128 | 0.179 |
| Ours-7k | 0.318 | 0.417 | 0.153 | 0.287 | 0.404 | 0.272 | 0.254 | 0.161 | 0.244 |
| Ours-30k | **0.205** | **0.336** | **0.103** | **0.210** | **0.317** | 0.220 | **0.204** | 0.129 | 0.205 |

**表 7：** Tanks&Temples 和 Deep Blending 场景的 SSIM 分数。

| 方法 | Truck | Train | Dr Johnson | Playroom |
| --- | ---: | ---: | ---: | ---: |
| Plenoxels | 0.774 | 0.663 | 0.787 | 0.802 |
| INGP-Base | 0.779 | 0.666 | 0.839 | 0.754 |
| INGP-Big | 0.800 | 0.689 | 0.854 | 0.779 |
| Mip-NeRF360 | 0.857 | 0.660 | **0.901** | 0.900 |
| Ours-7k | 0.840 | 0.694 | 0.853 | 0.896 |
| Ours-30k | **0.879** | **0.802** | 0.899 | **0.906** |

**表 8：** Tanks&Temples 和 Deep Blending 场景的 PSNR 分数。

| 方法 | Truck | Train | Dr Johnson | Playroom |
| --- | ---: | ---: | ---: | ---: |
| Plenoxels | 23.221 | 18.927 | 23.142 | 22.980 |
| INGP-Base | 23.260 | 20.170 | 27.750 | 19.483 |
| INGP-Big | 23.383 | 20.456 | 28.257 | 21.665 |
| Mip-NeRF360 | 24.912 | 19.523 | **29.140** | 29.657 |
| Ours-7k | 23.506 | 18.892 | 26.306 | 29.245 |
| Ours-30k | **25.187** | **21.097** | 28.766 | **30.044** |

**表 9：** Tanks&Temples 和 Deep Blending 场景的 LPIPS 分数。

| 方法 | Truck | Train | Dr Johnson | Playroom |
| --- | ---: | ---: | ---: | ---: |
| Plenoxels | 0.335 | 0.422 | 0.521 | 0.499 |
| INGP-Base | 0.274 | 0.386 | 0.381 | 0.465 |
| INGP-Big | 0.249 | 0.360 | 0.352 | 0.428 |
| Mip-NeRF360 | 0.159 | 0.354 | **0.237** | 0.252 |
| Ours-7k | 0.209 | 0.350 | 0.343 | 0.291 |
| Ours-30k | **0.148** | **0.218** | 0.244 | **0.241** |
