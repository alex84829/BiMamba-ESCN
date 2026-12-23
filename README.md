# BiMamba-ESCN
BiMamba-ESCN: Channel-Aligned Spectral–Connectivity Fusion with Bidirectional Axial State-Space Modeling for EEG-Based Assessment of Disorders of Consciousness

## Introduction <a name="Abstract"></a>
Distinguishing unresponsive wakefulness syndrome (UWS) from minimally conscious state (MCS) remains clinically challenging in disorders of consciousness (DoC). Electroencephalography (EEG) may complement behavioral assessment, but integrating spectral, connectivity, and temporal information remains difficult. We propose BiMamba-ESCN (Bidirectional Mamba-based EEG Spectral--Connectivity Network) for channel-aligned spectral--connectivity fusion and cross-epoch modeling. Grouped cross-attention (GCA) aligns and fuses spectral descriptors with connectivity-derived nodal strengths within a shared channel-by-band layout. A Mamba-inspired gated axial state-space (GASS) module captures bidirectional dependencies along the channel and temporal axes. Inputs comprised multi-epoch 10-channel EEG sequences of power spectral density, differential entropy, and nodal strengths derived from phase-locking value and weighted phase lag index. We evaluated 120 intensive care unit (ICU) patients with DoC using 10-fold patient-wise cross-validation, with reference diagnoses based on repeated Coma Recovery Scale--Revised (CRS-R) assessments. Patient-level evaluation was primary; all metrics are reported as mean $\pm$ SD across folds. Patient-level accuracy, F1-score, and ROC-AUC were $90.0 \pm 6.6\%$, $90.7 \pm 6.5\%$, and $97.7 \pm 4.0\%$, respectively; sequence-level values were $84.4 \pm 5.8\%$, $86.2 \pm 5.6\%$, and $93.3 \pm 4.2\%$. BiMamba-ESCN achieved the highest mean accuracy, F1-score, and ROC-AUC among seven models at both levels. Across band-ablation settings, $\alpha$-band removal caused the largest decreases in these metrics at both levels. These findings support the feasibility of 10-channel EEG for MCS/UWS discrimination. Independent prospective multicenter validation is needed to establish its clinical utility as an adjunct to CRS-R.

## Model Overview
<img width="4449" height="1490" alt="overall_picture" src="https://github.com/user-attachments/assets/63f8503b-2587-49e7-8824-b752b59c4fa7" />

Model Components

1.GCA: Topology-preserving cross-attention for structured fusion of spectral (PSD/DE) and connectivity (PLV/wPLI) features.

2.GASS: Bidirectional state-space modeling along channel and temporal axes with adaptive gating.

3.Topology Design: Maintains channel–frequency structure throughout the pipeline for physiologically meaningful representation.

## Usage

Installation
1) Clone the repository:<br />
```git clone https://github.com/alex84829/BiMamba-ESCN.git``` <br /><br />

2) Install the required dependencies<sup></sup>:<br />
```pip install -r BiMamba-ESCN/requirements.txt```

Run training

Run the following command to train the model:

```bash
python train.py
```

## Citation <a name="citation"></a>
"BiMamba-ESCN: Channel-Aligned Spectral–Connectivity Fusion with Bidirectional Axial State-Space Modeling for EEG-Based Assessment of Disorders of Consciousness" has been submitted to the journal Neurocomputing.

@misc{BiMamba-ESCN,

  title={BiMamba-ESCN: Channel-Aligned Spectral–Connectivity Fusion with Bidirectional Axial State-Space Modeling for EEG-Based Assessment of Disorders of Consciousness},

author={Feng Gao, Linbo Qing, Honggang Chen, Wangping Yu, Lindong Li, Li Gao, Yifan Yang, Guangyu Zong, Lei Wang, and Xi Zhu},

  note = {Manuscript submitted for publication},

}
