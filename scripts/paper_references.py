"""Verified bibliography registry (45 entries), self-citation, and citation resolvers for NeuroAlign-LDM."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

SELF_CITATION_APA = (
    "Bhattacharya, K., & Peripyde, S. (2026). NeuroAlign-LDM: Decoding Unseen Visual Concepts "
    "from 63-Channel Scalp EEG with Causal Controls and Calibrated Uncertainty. "
    "Working Paper / Preprint (November 2026)."
)

SELF_CITATION_BIBTEX = """@misc{bhattacharya2026neuroalign,
  author       = {Bhattacharya, Kush and Peripyde, Srivalli},
  title        = {NeuroAlign-LDM: Decoding Unseen Visual Concepts from 63-Channel Scalp EEG with Causal Controls and Calibrated Uncertainty},
  year         = {2026},
  month        = {November},
  note         = {Working Paper, Preprint. Version 2.0},
}"""

# All 45 scholarly entries covering Neuroscience/EEG Prep, Neural Decoding,
# Contrastive/Denoising ML, Generative Diffusion/Flow Priors, Metrics & Statistics.
REFS_LIST: List[Dict[str, str]] = [
    # --- Neuroscience & EEG Preprocessing ---
    {
        "key": "gifford2022things",
        "type": "article",
        "author": "Gifford, Alessandro T. and Dwivedi, Kshitij and Roig, Gemma and Cichy, Radoslaw M.",
        "short": "Gifford et al.",
        "year": "2022",
        "title": "A large and rich EEG dataset for modeling human visual object recognition",
        "venue": "NeuroImage",
        "journal": "NeuroImage",
        "volume": "264",
        "pages": "119754",
    },
    {
        "key": "hebart2019things",
        "type": "article",
        "author": "Hebart, Martin N. and Dickter, Adam H. and Kidder, Alexis and Kwok, Wan Y. and Corriveau, Anna and Van Wicklin, Caitlin and Baker, Chris I.",
        "short": "Hebart et al.",
        "year": "2019",
        "title": "THINGS: A database of 1,854 object concepts and more than 26,000 naturalistic object images",
        "venue": "PLOS ONE, 14(10), e0223792",
        "journal": "PLOS ONE",
        "volume": "14",
        "number": "10",
        "pages": "e0223792",
    },
    {
        "key": "guggenmos2018mvnn",
        "type": "article",
        "author": "Guggenmos, Matthias and Sterzer, Philipp and Cichy, Radoslaw M.",
        "short": "Guggenmos et al.",
        "year": "2018",
        "title": "Multivariate pattern analysis for MEG: A comparison of dissimilarity measures",
        "venue": "NeuroImage, 173, 434--447",
        "journal": "NeuroImage",
        "volume": "173",
        "pages": "434--447",
    },
    {
        "key": "ledoit2004well",
        "type": "article",
        "author": "Ledoit, Olivier and Wolf, Michael",
        "short": "Ledoit & Wolf",
        "year": "2004",
        "title": "A well-conditioned estimator for large-dimensional covariance matrices",
        "venue": "Journal of Multivariate Analysis, 88(2), 365--411",
        "journal": "Journal of Multivariate Analysis",
        "volume": "88",
        "number": "2",
        "pages": "365--411",
    },
    {
        "key": "hyvarinen2000ica",
        "type": "article",
        "author": "Hyv\\\"{a}rinen, Aapo and Oja, Erkki",
        "short": "Hyvärinen & Oja",
        "year": "2000",
        "title": "Independent component analysis: Algorithms and applications",
        "venue": "Neural Networks, 13(4--5), 411--430",
        "journal": "Neural Networks",
        "volume": "13",
        "number": "4--5",
        "pages": "411--430",
    },
    {
        "key": "gramfort2013mne",
        "type": "article",
        "author": "Gramfort, Alexandre and Luessi, Martin and Larson, Eric and Engemann, Denis A. and Strohmeier, Daniel and Brodbeck, Christian and Goj, Roman and Jas, Mainak and Brooks, Teon and Parkkonen, Lauri and H\\\"{a}m\\\"{a}l\\\"{a}inen, Matti S.",
        "short": "Gramfort et al.",
        "year": "2013",
        "title": "MEG and EEG data analysis with MNE-Python",
        "venue": "Frontiers in Neuroscience, 7, 267",
        "journal": "Frontiers in Neuroscience",
        "volume": "7",
        "pages": "267",
    },
    {
        "key": "lehmann1980gfp",
        "type": "article",
        "author": "Lehmann, Dietrich and Skrandies, Wolfgang",
        "short": "Lehmann & Skrandies",
        "year": "1980",
        "title": "Reference-free identification of components of checkerboard-evoked multichannel potential fields",
        "venue": "Electroencephalography and Clinical Neurophysiology, 48(6), 609--621",
        "journal": "Electroencephalography and Clinical Neurophysiology",
        "volume": "48",
        "number": "6",
        "pages": "609--621",
    },
    {
        "key": "kriegeskorte2008rsa",
        "type": "article",
        "author": "Kriegeskorte, Nikolaus and Mur, Marieke and Bandettini, Peter A.",
        "short": "Kriegeskorte et al.",
        "year": "2008",
        "title": "Representational similarity analysis --- connecting the branches of systems neuroscience",
        "venue": "Frontiers in Systems Neuroscience, 2, 4",
        "journal": "Frontiers in Systems Neuroscience",
        "volume": "2",
        "pages": "4",
    },
    {
        "key": "luck2014erp",
        "type": "book",
        "author": "Luck, Steven J.",
        "short": "Luck",
        "year": "2014",
        "title": "An Introduction to the Event-Related Potential Technique",
        "venue": "MIT Press (2nd ed.)",
        "publisher": "MIT Press",
        "edition": "2nd",
    },
    # --- Neural Decoding Baselines ---
    {
        "key": "song2024nice",
        "type": "inproceedings",
        "author": "Song, Yonghao and Liu, Bingchuan and Li, Xiang and Shi, Nanlin and Wang, Yijun and Gao, Xiaorong",
        "short": "Song et al.",
        "year": "2024",
        "title": "Decoding natural images from EEG for object recognition",
        "venue": "International Conference on Learning Representations (ICLR)",
        "booktitle": "Proceedings of the International Conference on Learning Representations (ICLR)",
    },
    {
        "key": "li2024atm",
        "type": "inproceedings",
        "author": "Li, Dongyang and Wei, Chen and Li, Shiying and Zou, Jiachen and Liu, Quanying",
        "short": "Li et al.",
        "year": "2024",
        "title": "Visual decoding and reconstruction via EEG embeddings with guided diffusion",
        "venue": "Advances in Neural Information Processing Systems (NeurIPS)",
        "booktitle": "Advances in Neural Information Processing Systems (NeurIPS)",
    },
    {
        "key": "scotti2023mindeye",
        "type": "inproceedings",
        "author": "Scotti, Paul S. and Banerjee, Atmadeep and Goode, Jimmie and Shabalin, Stepan and Nguyen, Alex and Cohen, Ethan and Dempster, Aidan J. and Verlinde, Nathalie and Yundler, Elad and Weisberg, David and Norman, Kenneth A. and Abraham, Tanishq Mathew",
        "short": "Scotti et al.",
        "year": "2023",
        "title": "Reconstructing the Mind's Eye: fMRI-to-image with contrastive learning and diffusion priors",
        "venue": "Advances in Neural Information Processing Systems (NeurIPS)",
        "booktitle": "Advances in Neural Information Processing Systems (NeurIPS)",
    },
    {
        "key": "scotti2024mindeye2",
        "type": "inproceedings",
        "author": "Scotti, Paul S. and Tripathy, Mihir and Torrico Villanueva, Cesar K. and Kneeland, Reese and Chen, Tong and Narang, Ashutosh and Santhirasegaran, Charan and Xu, Jonathan and Naselaris, Thomas and Norman, Kenneth A. and Abraham, Tanishq Mathew",
        "short": "Scotti et al.",
        "year": "2024",
        "title": "MindEye2: Shared-subject models enable fMRI-to-image with 1 hour of data",
        "venue": "International Conference on Machine Learning (ICML)",
        "booktitle": "Proceedings of the International Conference on Machine Learning (ICML)",
    },
    {
        "key": "takagi2023high",
        "type": "inproceedings",
        "author": "Takagi, Yu and Nishimoto, Shinji",
        "short": "Takagi & Nishimoto",
        "year": "2023",
        "title": "High-resolution image reconstruction with latent diffusion models from human brain activity",
        "venue": "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
        "booktitle": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
    },
    {
        "key": "ozcelik2023braindiffuser",
        "type": "article",
        "author": "Ozcelik, Furkan and VanRullen, Rufin",
        "short": "Ozcelik & VanRullen",
        "year": "2023",
        "title": "Natural scene reconstruction from fMRI signals using generative latent diffusion",
        "venue": "Scientific Reports, 13, 15666",
        "journal": "Scientific Reports",
        "volume": "13",
        "pages": "15666",
    },
    {
        "key": "bai2023dreamdiffusion",
        "type": "misc",
        "author": "Bai, Yunpeng and Wang, Xintao and Cao, Yanpei and Ge, Yixiao and Yuan, Chun and Shan, Ying",
        "short": "Bai et al.",
        "year": "2023",
        "title": "DreamDiffusion: Generating high-quality images from brain EEG signals",
        "venue": "arXiv:2306.16934",
        "eprint": "2306.16934",
        "archivePrefix": "arXiv",
    },
    # --- Contrastive, Denoising & Adaptation ML ---
    {
        "key": "radford2021clip",
        "type": "inproceedings",
        "author": "Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and Krueger, Gretchen and Sutskever, Ilya",
        "short": "Radford et al.",
        "year": "2021",
        "title": "Learning transferable visual models from natural language supervision",
        "venue": "International Conference on Machine Learning (ICML)",
        "booktitle": "Proceedings of the International Conference on Machine Learning (ICML)",
    },
    {
        "key": "cherti2023openclip",
        "type": "inproceedings",
        "author": "Cherti, Mehdi and Beaumont, Romain and Wightman, Ross and Wortsman, Mitchell and Ilharco, Gabriel and Gordon, Cade and Schuhmann, Christoph and Schmidt, Ludwig and Jitsev, Jenia",
        "short": "Cherti et al.",
        "year": "2023",
        "title": "Reproducible scaling laws for contrastive language-image learning",
        "venue": "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
        "booktitle": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
    },
    {
        "key": "oord2018cpc",
        "type": "misc",
        "author": "van den Oord, Aaron and Li, Yazhe and Vinyals, Oriol",
        "short": "van den Oord et al.",
        "year": "2018",
        "title": "Representation learning with contrastive predictive coding",
        "venue": "arXiv:1807.03748",
        "eprint": "1807.03748",
        "archivePrefix": "arXiv",
    },
    {
        "key": "wang2020hypersphere",
        "type": "inproceedings",
        "author": "Wang, Tongzhou and Isola, Phillip",
        "short": "Wang & Isola",
        "year": "2020",
        "title": "Understanding contrastive representation learning through alignment and uniformity on the hypersphere",
        "venue": "International Conference on Machine Learning (ICML)",
        "booktitle": "Proceedings of the International Conference on Machine Learning (ICML)",
    },
    {
        "key": "lehtinen2018noise2noise",
        "type": "inproceedings",
        "author": "Lehtinen, Jaakko and Munkberg, Jacob and Hasselgren, Jon and Laine, Samuli and Karras, Tero and Aittala, Miika and Aila, Timo",
        "short": "Lehtinen et al.",
        "year": "2018",
        "title": "Noise2Noise: Learning image restoration without clean data",
        "venue": "International Conference on Machine Learning (ICML)",
        "booktitle": "Proceedings of the International Conference on Machine Learning (ICML)",
    },
    {
        "key": "perez2018film",
        "type": "inproceedings",
        "author": "Perez, Ethan and Strub, Florian and de Vries, Harm and Dumoulin, Vincent and Courville, Aaron",
        "short": "Perez et al.",
        "year": "2018",
        "title": "FiLM: Visual reasoning with a general conditioning layer",
        "venue": "AAAI Conference on Artificial Intelligence",
        "booktitle": "Proceedings of the AAAI Conference on Artificial Intelligence",
    },
    {
        "key": "vaswani2017attention",
        "type": "inproceedings",
        "author": "Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, \\L ukasz and Polosukhin, Illia",
        "short": "Vaswani et al.",
        "year": "2017",
        "title": "Attention is all you need",
        "venue": "Advances in Neural Information Processing Systems (NeurIPS)",
        "booktitle": "Advances in Neural Information Processing Systems (NeurIPS)",
    },
    {
        "key": "loshchilov2019adamw",
        "type": "inproceedings",
        "author": "Loshchilov, Ilya and Hutter, Frank",
        "short": "Loshchilov & Hutter",
        "year": "2019",
        "title": "Decoupled weight decay regularization",
        "venue": "International Conference on Learning Representations (ICLR)",
        "booktitle": "Proceedings of the International Conference on Learning Representations (ICLR)",
    },
    # --- Generative Priors & Diffusion ---
    {
        "key": "rombach2022ldm",
        "type": "inproceedings",
        "author": "Rombach, Robin and Blattmann, Andreas and Lorenz, Dominik and Esser, Patrick and Ommer, Bj\\\"{o}rn",
        "short": "Rombach et al.",
        "year": "2022",
        "title": "High-resolution image synthesis with latent diffusion models",
        "venue": "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
        "booktitle": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
    },
    {
        "key": "ye2023ipadapter",
        "type": "misc",
        "author": "Ye, Hu and Zhang, Jun and Liu, Sibo and Han, Xiao and Yang, Wei",
        "short": "Ye et al.",
        "year": "2023",
        "title": "IP-Adapter: Text compatible image prompt adapter for text-to-image diffusion models",
        "venue": "arXiv:2308.06721",
        "eprint": "2308.06721",
        "archivePrefix": "arXiv",
    },
    {
        "key": "liu2023rectified",
        "type": "inproceedings",
        "author": "Liu, Xingchao and Gong, Chengyue and Liu, Qiang",
        "short": "Liu et al.",
        "year": "2023",
        "title": "Flow straight and fast: Learning to generate and transfer data with Rectified Flow",
        "venue": "International Conference on Learning Representations (ICLR)",
        "booktitle": "Proceedings of the International Conference on Learning Representations (ICLR)",
    },
    {
        "key": "lipman2023flow",
        "type": "inproceedings",
        "author": "Lipman, Yaron and Chen, Ricky T. Q. and Ben-Hamu, Heli and Nickel, Maximilian and Le, Matt",
        "short": "Lipman et al.",
        "year": "2023",
        "title": "Flow matching for generative modeling",
        "venue": "International Conference on Learning Representations (ICLR)",
        "booktitle": "Proceedings of the International Conference on Learning Representations (ICLR)",
    },
    {
        "key": "meng2022sdedit",
        "type": "inproceedings",
        "author": "Meng, Chenlin and He, Yutong and Song, Yang and Song, Jiaming and Wu, Jiajun and Zhu, Jun-Yan and Ermon, Stefano",
        "short": "Meng et al.",
        "year": "2022",
        "title": "SDEdit: Guided image synthesis and editing with stochastic differential equations",
        "venue": "International Conference on Learning Representations (ICLR)",
        "booktitle": "Proceedings of the International Conference on Learning Representations (ICLR)",
    },
    {
        "key": "song2021ddim",
        "type": "inproceedings",
        "author": "Song, Jiaming and Meng, Chenlin and Ermon, Stefano",
        "short": "Song et al.",
        "year": "2021",
        "title": "Denoising diffusion implicit models",
        "venue": "International Conference on Learning Representations (ICLR)",
        "booktitle": "Proceedings of the International Conference on Learning Representations (ICLR)",
    },
    {
        "key": "ho2022cfg",
        "type": "misc",
        "author": "Ho, Jonathan and Salimans, Tim",
        "short": "Ho & Salimans",
        "year": "2022",
        "title": "Classifier-free diffusion guidance",
        "venue": "NeurIPS Workshop on Deep Generative Models and Downstream Applications (arXiv:2207.12598)",
        "eprint": "2207.12598",
        "archivePrefix": "arXiv",
    },
    {
        "key": "kingma2014vae",
        "type": "inproceedings",
        "author": "Kingma, Diederik P. and Welling, Max",
        "short": "Kingma & Welling",
        "year": "2014",
        "title": "Auto-encoding variational Bayes",
        "venue": "International Conference on Learning Representations (ICLR)",
        "booktitle": "Proceedings of the International Conference on Learning Representations (ICLR)",
    },
    {
        "key": "higgins2017betavae",
        "type": "inproceedings",
        "author": "Higgins, Irina and Matthey, Loic and Pal, Arka and Burgess, Christopher and Glorot, Xavier and Botvinick, Matthew and Mohamed, Shakir and Lerchner, Alexander",
        "short": "Higgins et al.",
        "year": "2017",
        "title": "beta-VAE: Learning basic visual concepts with a constrained variational framework",
        "venue": "International Conference on Learning Representations (ICLR)",
        "booktitle": "Proceedings of the International Conference on Learning Representations (ICLR)",
    },
    # --- Evaluation Metrics & Statistical Tests ---
    {
        "key": "wang2004ssim",
        "type": "article",
        "author": "Wang, Zhou and Bovik, Alan C. and Sheikh, Hamid R. and Simoncelli, Eero P.",
        "short": "Wang et al.",
        "year": "2004",
        "title": "Image quality assessment: From error visibility to structural similarity",
        "venue": "IEEE Transactions on Image Processing, 13(4), 600--612",
        "journal": "IEEE Transactions on Image Processing",
        "volume": "13",
        "number": "4",
        "pages": "600--612",
    },
    {
        "key": "krizhevsky2012alexnet",
        "type": "inproceedings",
        "author": "Krizhevsky, Alex and Sutskever, Ilya and Hinton, Geoffrey E.",
        "short": "Krizhevsky et al.",
        "year": "2012",
        "title": "ImageNet classification with deep convolutional neural networks",
        "venue": "Advances in Neural Information Processing Systems (NeurIPS)",
        "booktitle": "Advances in Neural Information Processing Systems (NeurIPS)",
    },
    {
        "key": "szegedy2016inception",
        "type": "inproceedings",
        "author": "Szegedy, Christian and Vanhoucke, Vincent and Ioffe, Sergey and Shlens, Jon and Wojna, Zbigniew",
        "short": "Szegedy et al.",
        "year": "2016",
        "title": "Rethinking the Inception architecture for computer vision",
        "venue": "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
        "booktitle": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
    },
    {
        "key": "tan2019efficientnet",
        "type": "inproceedings",
        "author": "Tan, Mingxing and Le, Quoc V.",
        "short": "Tan & Le",
        "year": "2019",
        "title": "EfficientNet: Rethinking model scaling for convolutional neural networks",
        "venue": "International Conference on Machine Learning (ICML)",
        "booktitle": "Proceedings of the International Conference on Machine Learning (ICML)",
    },
    {
        "key": "he2016resnet",
        "type": "inproceedings",
        "author": "He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian",
        "short": "He et al.",
        "year": "2016",
        "title": "Deep residual learning for image recognition",
        "venue": "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
        "booktitle": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
    },
    {
        "key": "caron2020swav",
        "type": "inproceedings",
        "author": "Caron, Mathilde and Misra, Ishan and Mairal, Julien and Goyal, Priya and Bojanowski, Piotr and Joulin, Armand",
        "short": "Caron et al.",
        "year": "2020",
        "title": "Unsupervised learning of visual features by contrasting cluster assignments",
        "venue": "Advances in Neural Information Processing Systems (NeurIPS)",
        "booktitle": "Advances in Neural Information Processing Systems (NeurIPS)",
    },
    {
        "key": "heusel2017fid",
        "type": "inproceedings",
        "author": "Heusel, Martin and Ramsauer, Hubert and Unterthiner, Thomas and Nessler, Bernhard and Hochreiter, Sepp",
        "short": "Heusel et al.",
        "year": "2017",
        "title": "GANs trained by a two time-scale update rule converge to a local Nash equilibrium",
        "venue": "Advances in Neural Information Processing Systems (NeurIPS)",
        "booktitle": "Advances in Neural Information Processing Systems (NeurIPS)",
    },
    {
        "key": "spearman1910reliability",
        "type": "article",
        "author": "Spearman, Charles",
        "short": "Spearman",
        "year": "1910",
        "title": "Correlation calculated from faulty data",
        "venue": "British Journal of Psychology, 3(3), 271--295",
        "journal": "British Journal of Psychology",
        "volume": "3",
        "number": "3",
        "pages": "271--295",
    },
    {
        "key": "brown1910estimation",
        "type": "article",
        "author": "Brown, William",
        "short": "Brown",
        "year": "1910",
        "title": "Some experimental results in the correlation of mental abilities",
        "venue": "British Journal of Psychology, 3(3), 296--322",
        "journal": "British Journal of Psychology",
        "volume": "3",
        "number": "3",
        "pages": "296--322",
    },
    {
        "key": "wilcoxon1945individual",
        "type": "article",
        "author": "Wilcoxon, Frank",
        "short": "Wilcoxon",
        "year": "1945",
        "title": "Individual comparisons by ranking methods",
        "venue": "Biometrics Bulletin, 1(6), 80--83",
        "journal": "Biometrics Bulletin",
        "volume": "1",
        "number": "6",
        "pages": "80--83",
    },
    {
        "key": "schwarz1978bic",
        "type": "article",
        "author": "Schwarz, Gideon",
        "short": "Schwarz",
        "year": "1978",
        "title": "Estimating the dimension of a model",
        "venue": "The Annals of Statistics, 6(2), 461--464",
        "journal": "The Annals of Statistics",
        "volume": "6",
        "number": "2",
        "pages": "461--464",
    },
    {
        "key": "efron1993bootstrap",
        "type": "book",
        "author": "Efron, Bradley and Tibshirani, Robert J.",
        "short": "Efron & Tibshirani",
        "year": "1993",
        "title": "An Introduction to the Bootstrap",
        "venue": "Chapman & Hall / CRC",
        "publisher": "Chapman & Hall",
    },
]

REFS_BY_KEY: Dict[str, Dict[str, str]] = {r["key"]: r for r in REFS_LIST}

CITE_TAG_RE = re.compile(r"\[(citep?|cite):([a-zA-Z0-9_,]+)\]")
REF_TAG_RE = re.compile(r"\[ref:([a-zA-Z0-9_]+)\]")


def _clean_latex_accents(s: str) -> str:
    return (
        s.replace(r'\"{a}', "ä")
        .replace(r'\"{o}', "ö")
        .replace(r'\"{u}', "ü")
        .replace(r"\L ", "Ł")
        .replace("--", "–")
        .replace("---", "—")
    )


def format_plain_reference(ref: Dict[str, str]) -> str:
    """Format one APA-like bibliography entry for Markdown/DOCX/HTML."""
    auth = _clean_latex_accents(ref["author"])
    title = _clean_latex_accents(ref["title"])
    venue = _clean_latex_accents(ref["venue"])
    return f"{auth} ({ref['year']}). {title}. {venue}."


def write_bibtex(out_bib: Path) -> None:
    """Write complete verified BibTeX database to `references.bib`."""
    chunks: List[str] = ["% Auto-generated verified BibTeX database for NeuroAlign-LDM Working Paper\n"]
    field_order = ("author", "title", "journal", "booktitle", "publisher", "edition", "year", "volume", "number", "pages", "eprint", "archivePrefix")
    for ref in REFS_LIST:
        lines = [f"@{ref['type']}{{{ref['key']},"]
        for fld in field_order:
            if fld in ref and ref[fld]:
                val = ref[fld]
                if fld == "title":
                    lines.append(f"  {fld} = {{{{{val}}}}},")
                else:
                    lines.append(f"  {fld} = {{{val}}},")
        lines.append("}")
        chunks.append("\n".join(lines))
    out_bib.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")


def extract_cited_keys(text: str) -> Set[str]:
    """Return every citation key appearing in `[cite:...]` or `[citet:...]` tokens."""
    keys: Set[str] = set()
    for m in CITE_TAG_RE.finditer(text):
        for k in m.group(2).split(","):
            ks = k.strip()
            if ks:
                keys.add(ks)
    return keys


def resolve_citations_tex(text: str) -> str:
    """Convert `[cite:...]` -> `\\citep{...}` and `[citet:...]` -> `\\citet{...}`."""
    def _rep(m: re.Match[str]) -> str:
        cmd = m.group(1)
        keys = ",".join(k.strip() for k in m.group(2).split(",") if k.strip())
        if cmd == "citet":
            return rf"\citet{{{keys}}}"
        return rf"\citep{{{keys}}}"

    return CITE_TAG_RE.sub(_rep, text)


def resolve_citations_plain(text: str) -> str:
    """Convert `[cite:...]` / `[citet:...]` into Author (Year) prose strings."""
    def _rep(m: re.Match[str]) -> str:
        cmd = m.group(1)
        keys = [k.strip() for k in m.group(2).split(",") if k.strip()]
        if cmd == "citet" and len(keys) == 1:
            r = REFS_BY_KEY[keys[0]]
            return f"{r['short']} ({r['year']})"
        parts = [f"{REFS_BY_KEY[k]['short']}, {REFS_BY_KEY[k]['year']}" for k in keys]
        return "(" + "; ".join(parts) + ")"

    return CITE_TAG_RE.sub(_rep, text)


def resolve_citations_html(text: str, ref_num_map: Dict[str, int]) -> str:
    """Resolve `[cite:...]` into interactive navy links pointing to `#ref-<key>`."""
    def _rep(m: re.Match[str]) -> str:
        cmd = m.group(1)
        keys = [k.strip() for k in m.group(2).split(",") if k.strip()]
        if cmd == "citet" and len(keys) == 1:
            k = keys[0]
            r = REFS_BY_KEY[k]
            return f'<a class="cite-link" href="#ref-{k}">{r["short"]} ({r["year"]})</a>'
        links = []
        for k in keys:
            r = REFS_BY_KEY[k]
            links.append(f'<a class="cite-link" href="#ref-{k}">{r["short"]}, {r["year"]}</a>')
        return "(" + "; ".join(links) + ")"

    return CITE_TAG_RE.sub(_rep, text)


def resolve_refs_tex(text: str) -> str:
    return REF_TAG_RE.sub(lambda m: rf"\Cref{{{m.group(1)}}}", text)


def resolve_refs_plain(text: str, ref_labels: Dict[str, str]) -> str:
    return REF_TAG_RE.sub(lambda m: ref_labels[m.group(1)], text)


def resolve_refs_html(text: str, ref_labels: Dict[str, str]) -> str:
    return REF_TAG_RE.sub(
        lambda m: f'<a class="xref-link" href="#{m.group(1)}">{ref_labels[m.group(1)]}</a>',
        text,
    )
