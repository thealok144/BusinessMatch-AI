# BusinessMatch AI
**An Intelligent Machine Learning System for Business Entity Resolution and Duplicate Detection**

> **B.Tech Computer Science and Engineering — Major Project**  
> **Institution:** Pranveer Singh Institute of Technology (PSIT), Kanpur  
> **University:** Dr. A.P.J. Abdul Kalam Technical University (AKTU)  
> **Supervisor:** Prof. Prasun Tripathi, Assistant Professor  

---

## 1. Overview
**BusinessMatch AI** links noisy, unstandardized business records across multiple datasets (`Dataset A` and `Dataset B`) to determine whether pairs refer to the same real-world business entity. The system combines Unicode/legal-suffix normalization, character n-gram TF-IDF blocking, 12-dimensional pairwise similarity feature engineering, and a `HistGradientBoostingClassifier` optimized for **Macro $F_{0.5}$**, wrapped in an interactive **Streamlit** application with human-in-the-loop verification and CSV export.

## 2. System Architecture

```mermaid
flowchart TD
    A[Upload Dataset A & Dataset B CSV/TSV] --> B[Input Validation & Alias Mapping]
    B --> C[Unicode, Legal Suffix & Street Normalization]
    C --> D[Character 3-4 Gram TF-IDF Blocking by Country]
    D --> E[12-Feature Pairwise Similarity Extractor]
    E --> F[HistGradientBoostingClassifier Inference]
    F --> G{Probability Thresholding}
    G -->|p >= 0.75| H[Confirmed MATCH]
    G -->|0.35 <= p < 0.75| I[UNCERTAIN_REVIEW Queue]
    G -->|p < 0.35| J[NON_MATCH / Singleton]
    H & I --> K[Human-in-the-Loop Streamlit Review & CSV Export]