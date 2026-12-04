# Model dashboard

The React app provides **Perceptron** (AND and OR) and **Neural Networks**
(MLP XOR, ANN, CNN, ResNet-18, ConvNeXt-Tiny, and EfficientNet-B0). The ANN,
CNN, and vision models use the local multi-class weather dataset. Their result
pages show training loss and accuracy graphs, a confusion-matrix heatmap, test
accuracy, a per-class classification report, and sample predictions with their
actual and predicted weather classes.

Install the Python dependencies and start Flask:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m models.app
```

In another terminal, start the React app:

```powershell
npm run dev
```

Select a model under its sidebar dropdown. Vite forwards API requests to Flask
on port 5000. Vision model selections train the classifier head on demand;
pretrained weights are used for their backbones. Generated model graphs and
ANN test-image examples are saved in `static/charts/` when their result pages
are loaded.
