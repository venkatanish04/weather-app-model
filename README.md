# Model dashboard

The React app provides a sidebar for AND, OR, MLP XOR, and ANN results. The ANN
uses the local multi-class weather dataset.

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

Select a model under **Model** in the sidebar. Vite forwards API requests to
Flask on port 5000. Generated model graphs and ANN test-image examples are
saved in `static/charts/` when their result pages are loaded.
