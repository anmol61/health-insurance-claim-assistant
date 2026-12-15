# Health Insurance Claims Assistant — Streamlit
Python 3.11 recommended. Synthetic demo only.

1. Create a virtual environment: `python -m venv .venv`.
2. Activate it (Windows PowerShell: `.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`).
3. Install: `pip install -r requirements.txt`.
4. Copy `.env.example` to `.env` and enter your authorized Azure endpoint, key and deployment names. Preserve the original endpoint format (the existing client appends `/v1`).
5. Run `streamlit run app.py` and open http://localhost:8501.

The bundled FAISS index uses the original embedding deployment. If changing embedding models, rebuild with `python ingest.py` using authorized credentials. The assessment and comparison tabs work without Azure. Chat requires Azure connectivity. No React or FastAPI process is needed.

The original RAG and claim engine are retained. The form requires valid dates and amounts; the chart shows reconciled insurer/patient shares. Existing chat extraction and policy-rule limitations remain. This is not a production claims system. Do not publish real patient data or employer credentials. Public hosting requires authorization, access controls and usage limits.
