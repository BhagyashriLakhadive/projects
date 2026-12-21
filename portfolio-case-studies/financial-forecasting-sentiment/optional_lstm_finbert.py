"""Optional, external-data adapters. Requires transformers, torch and optionally yfinance.
FinBERT probabilities replace simulated probabilities; no inference is claimed in the offline notebook.
"""
import pandas as pd


def score_headlines(headlines, batch_size=16):
    from transformers import pipeline
    classifier=pipeline("text-classification",model="ProsusAI/finbert",top_k=None)
    result=classifier(headlines["headline"].tolist(),batch_size=batch_size,truncation=True)
    scores=pd.DataFrame([{r["label"].lower():r["score"] for r in group} for group in result])
    return pd.concat([headlines.reset_index(drop=True),scores],axis=1)


def download_prices(symbol,start,end):
    import yfinance as yf
    frame=yf.download(symbol,start=start,end=end,auto_adjust=True,progress=False)
    if frame.empty: raise ValueError("No market data returned")
    if isinstance(frame.columns,pd.MultiIndex):
        frame.columns=frame.columns.get_level_values(0)
    return frame.rename(columns=str.lower)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Score timestamped financial headlines with FinBERT.")
    parser.add_argument("input_csv",help="Columns published_at, headline; timestamps in exchange timezone")
    parser.add_argument("output_csv")
    args=parser.parse_args()
    scores=score_headlines(pd.read_csv(args.input_csv))
    scores.to_csv(args.output_csv,index=False)
