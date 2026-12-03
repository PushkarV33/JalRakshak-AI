# JalRakshak AI 💧
**AI-assisted water-waste risk screening | SDG 6: Clean Water and Sanitation**

JalRakshak AI is a student Streamlit prototype that uses a Random Forest classifier to demonstrate how water-use and maintenance indicators could be screened for inspection priority.

## Run locally
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## ML note and limitations
The dataset and labels are synthetic. Any holdout score describes only this synthetic demonstration split, not real-world performance. No live sensors or utility databases are connected, no work orders are sent, and no water savings are measured. Qualified human inspection is required for real concerns.
