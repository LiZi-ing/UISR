# Third-party source and dependency notices

The original PSE/PSRN source in `model` and `utils` derives from
https://github.com/intell-sci-comput/PSE at commit
7105caba63e754150dd3b160443984456ec99cd7.
Retain the full original MIT license in LICENSE, including
Copyright (c) 2024 intell-sci-comput. Existing UISR adaptations do not
relicense any upstream third-party component.

Ordinary pip dependencies are not bundled as source/binaries in this candidate.
They retain their own licenses: DEAP (LGPLv3); PyTorch (BSD-style and its
third-party notices); SymPy, NumPy, SciPy, Numba, llvmlite, scikit-learn,
pandas and mpmath (their respective BSD-style licenses/notices); PyYAML (MIT);
tqdm (MPL2/MIT components); SymEngine (MIT wrapper and included component
licenses, including GMP alternatives). Preserve the actual distribution license
texts when redistributing those distributions. CUDA components require their
own applicable terms. No Torch/CUDA binaries are included in this package.

New UISR contributions: Copyright (c) 2026 Ziting Li, MIT License.
This notice does not replace original third-party ownership or license terms.
The six experimental CSVs in data/experimental/Cr2O3/ and
 data/experimental/PU/ are separately licensed CC BY 4.0; see README License.
No dataset ownership is inferred from software authorship. This data grant does
not extend to Section 4.1 synthetic data or third-party resources.

## Local upstream provenance record

Upstream repository: https://github.com/intell-sci-comput/PSE
Commit: 7105caba63e754150dd3b160443984456ec99cd7
Recorded local branch: baseline/pse-7105cab
Recorded local tag: upstream-pse-7105cab
Recorded local remote name: upstream

The branch, tag and remote names above, retention of the full upstream Git
history, and the recorded policy against tracked upstream-source modifications
refer to the local provenance checkout. They do not imply that the public UISR
package contains the original Git history or that UISR adaptations are absent.
The complete 1,240-entry upstream source SHA manifest remains a local provenance
record and is not included in the public distribution.

Upstream license: MIT. Original copyright: Copyright (c) 2024 intell-sci-comput.
The full upstream MIT text is retained in LICENSE; original source copyright
headers and applicable third-party terms are preserved. New UISR contributions
and dataset licensing do not replace this upstream copyright or license.
