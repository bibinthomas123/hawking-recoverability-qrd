# Black Holes as Rate-Distortion Channels

This repository contains the code, simulations, and figures accompanying the research work:

**"Black Holes as Rate-Distortion Channels: A Quantum Information-Theoretic Bound on Hawking Radiation Recoverability"**

---

## 📌 Overview

The black hole information paradox is traditionally framed as a binary question — whether information is lost or preserved.

This project reformulates the problem using **quantum rate–distortion theory (QRD)**, introducing a new operational quantity:

> **Reconstruction distortion** — how accurately an infalling quantum state can be recovered from Hawking radiation.

---

## 🧠 Key Contributions

* Models black hole evaporation as a **quantum channel**

* Derives a **tight lower bound on distortion**:

 $$
D^* \geq \frac{1}{2} \left( 1 - \frac{I(A\rangle B)_t}{S_0} \right) - \frac{1}{S_0}
$$

* Introduces the **Quantum–Classical Recoverability Gap (QC-gap)**

* Connects:

  * Page curve → information content
  * Hayden–Preskill → recoverability
  * This work → **fidelity limits**

---

## 📊 Figures Generated

The code produces publication-quality figures:

* Coherent Information (Page curve)
* Entropy evolution
* Distortion vs time
* Recovery fidelity
* QC-gap surface
* Mutual information dynamics

---

## ⚙️ Installation

```bash
git clone https://github.com/bibinthomas123/hawking-recoverability-qrd.git
cd hawking-recoverability-qrd
pip install -r requirements.txt
```

---

## ▶️ Running the Simulation

```bash
python blackhole information.py
```

Outputs:

* Figures saved in `/figures/`
* Numerical results printed in terminal

---

## 🧪 Model Details

* System size: `n = 8 qubits`
* Haar-random unitary scrambling
* Decoders:

  * Identity (baseline)
  * Classical decoder
  * Hayden–Preskill (approximate)

---

## 📁 Project Structure

```
.
├── blackhole information.py                  # Full simulation pipeline
├── figures/                                  # Generated figures
├── requirements.txt
├── README.md
```

---

## ⚠️ Notes

* Simulations are limited to small systems (n ≤ 8) due to exponential scaling
* Results are **qualitative validation**, not full physical models
* QC-gap is a **conditional hypothesis**, not a proven theorem


---

## 🤝 Contributions

Open to discussions, improvements, and extensions — especially:

* Larger system simulations
* SYK / JT gravity implementations
* Analytical refinements

---

## 📧 Contact

Bibin Thomas
Otto von Guericke University Magdeburg
Email: [bibin.thomas@st.ovgu.de](mailto:bibin.thomas@st.ovgu.de)
