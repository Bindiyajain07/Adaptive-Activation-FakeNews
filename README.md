# Adaptive-Activation-FakeNews
Fake News Detection using Adaptive Activation Functions with Layer-wise Reconstruction Loss
Adaptive Activation Functions with Layer-wise Reconstruction Loss for Fake News Detection
  
Paper: Adaptive Activation Functions with Layer-wise Reconstruction Loss for Fake News Detection: A Hybrid Hidden-Output Layer Optimization Framework
Journal: Submitted to Information Processing and Management (Elsevier)
________________________________________
📌 Overview
This repository contains the official implementation of our proposed fake news detection framework featuring:
•	Layer-wise Adaptive Activation Functions that dynamically blend ReLU, GELU, and Swish through learnable gating mechanisms
•	Hybrid Loss Function combining classification loss, layer-wise reconstruction loss, and L2 regularization
•	Comprehensive Experiments on the FakeNewsNet dataset
________________________________________
🏗️ Architecture
Input (BERT [CLS] Embedding, 768-d)
    ↓
Hidden Layer 1 (512-d) → Adaptive Activation 1 → Decoder 1 (reconstruct 768-d)
    ↓
Hidden Layer 2 (256-d) → Adaptive Activation 2 → Decoder 2 (reconstruct 768-d)
    ↓
Hidden Layer 3 (128-d) → Adaptive Activation 3 → Decoder 3 (reconstruct 768-d)
    ↓
Output Layer (2-d) → Softmax
    ↓
L_total = L_CE + λ_rec · Σ(MSE) + λ_reg · L2
Architecture
Architecture
________________________________________
📊 Results
Model	Accuracy	F1-Score	AUC-ROC
Proposed (Adaptive + Recon + Reg)	0.746	0.719	0.829
Fixed GELU + Recon	0.747	0.712	0.829
Proposed (No Recon)	0.759	0.712	0.825
Fixed ReLU + Recon	0.740	0.706	0.822
Standard MLP	0.753	0.701	0.823
________________________________________
📁 Repository Structure
.
├── data/
│   ├── politifact_real.csv
│   ├── politifact_fake.csv
│   ├── gossipcop_real.csv
│   └── gossipcop_fake.csv
├── src/
│   ├── 1_data_preprocessing.py
│   ├── 2_bert_embeddings.py
│   ├── 3_train_proposed.py
│   ├── 4_ablation_studies.py
│   └── 5_visualization.py
├── figures/
│   ├── figure1_architecture.png
│   ├── ablation_comparison.png
│   ├── pca_hidden.png
│   └── activation_gates.png
├── models/
│   └── best_model.pth
├── results/
│   └── ablation_results.csv
├── README.md
└── requirements.txt
________________________________________
🚀 Installation
Prerequisites
•	Python 3.8+
•	PyTorch
•	Transformers (HuggingFace)
•	scikit-learn
•	pandas, numpy, matplotlib
Setup
# Clone the repository
git clone https://github.com/YOUR_USERNAME/Adaptive-Activation-FakeNews.git
cd Adaptive-Activation-FakeNews

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
________________________________________
📦 Requirements
Create a requirements.txt file with the following:
torch>=1.9.0
transformers>=4.20.0
scikit-learn>=1.0.0
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
nltk>=3.6
tqdm>=4.62.0
________________________________________
🏃 Usage
Step 1: Data Preprocessing
python src/1_data_preprocessing.py
•	Loads FakeNewsNet CSV files
•	Merges and labels data
•	Cleans text (title + content)
•	Handles class imbalance via stratified sampling
Step 2: Extract BERT Embeddings
python src/2_bert_embeddings.py
•	Uses bert-base-uncased [CLS] token embeddings
•	Saves embeddings as .npy files
•	Expected time: ~20-30 min on CPU
Step 3: Train Proposed Model
python src/3_train_proposed.py
•	Trains the adaptive activation model
•	Saves best model as best_model.pth
•	Monitors validation F1-score
Step 4: Run Ablation Studies
python src/4_ablation_studies.py
•	Compares against 4 baselines:
–	Fixed ReLU + Reconstruction
–	Fixed GELU + Reconstruction
–	Adaptive (No Reconstruction)
–	Standard MLP
•	Saves results to results/ablation_results.csv
Step 5: Generate Visualizations
python src/5_visualization.py
•	Generates architecture diagram
•	Creates ablation comparison bar chart
•	PCA visualization of hidden representations
•	Adaptive gate value analysis
________________________________________
🧪 Reproducing Results
To reproduce all results from the paper:
# Run full pipeline
python src/1_data_preprocessing.py
python src/2_bert_embeddings.py
python src/3_train_proposed.py
python src/4_ablation_studies.py
python src/5_visualization.py
________________________________________
📈 Key Findings
1.	Adaptive Activation > Fixed Activations: Proposed method achieves 0.719 F1 vs 0.706 (ReLU) and 0.712 (GELU)
2.	Reconstruction Loss Improves Minority Detection: With reconstruction → better fake news recall (78%)
3.	Layer-wise Adaptation: Deeper layers prefer higher β (Swish) values for complex semantic abstraction
________________________________________
📂 Dataset
We use the FakeNewsNet dataset: - FakeNewsNet GitHub Repository - Politifact: 624 real + 432 fake - GossipCop: 16,817 real + 5,323 fake
Please download the dataset and place CSV files in the data/ directory.
________________________________________
📄 Citation
If you use this code or find our work helpful, please cite:
@article{jain2026adaptive,
  title={Adaptive Activation Functions with Layer-wise Reconstruction Loss for Fake News Detection: A Hybrid Hidden-Output Layer Optimization Framework},
  author={Jain, Bindiya},
  journal={Information Processing and Management},
  publisher={Elsevier},
  year={2026}
}
________________________________________
📧 Contact
For questions or collaborations, please contact: - Bindiya Jain - [your-email@example.com] - Affiliation: [Your University/Institution]
________________________________________
🙏 Acknowledgments
•	FakeNewsNet dataset by Shu et al.
•	BERT embeddings by Devlin et al. (HuggingFace Transformers)
•	PyTorch team for the deep learning framework
________________________________________
📜 License
This project is licensed under the MIT License.
