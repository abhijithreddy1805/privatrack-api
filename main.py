from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import json
import os
import io
import csv
from openai import AzureOpenAI

# 1. Initialize FastAPI and Configure Open CORS for Cloud Deployment
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows your live Vercel frontend to communicate with this API
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Secure Azure OpenAI Client Setup via Environment Variables
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "your-default-endpoint-if-local")
api_key = os.getenv("AZURE_OPENAI_API_KEY", os.getenv("AZURE_OPENAI_KEY", "your-default-key-if-local"))

client = AzureOpenAI(
    azure_endpoint=endpoint,
    api_key=api_key,
    api_version="2025-03-01-preview"
)

# 3. Global Categories
CORE_CATEGORIES = [
    "Groceries", "Utilities", "Investments", "Transport", "Dining", 
    "Salary", "Shopping", "Housing", "Entertainment", "Insurance", 
    "Medical", "Travel", "Education", "Savings", "Cash", "Miscellaneous"
]

# 4. CSV Normalization Engine
def process_csv_dataframe(df):
    """Normalize incoming bank dataframe columns intelligently."""
    # Clean up column headers (remove extra spaces)
    df.columns = [str(col).strip() for col in df.columns]
    
    rename_dict = {}
    withdrawal_col = None
    deposit_col = None
    
    # Ensure we only map the description column ONCE
    found_description = False

    for col in df.columns:
        col_lower = col.lower()
        
        # 1. Find Date
        if 'date' in col_lower and 'posted' not in col_lower:
            rename_dict[col] = 'date'
            
        # 2. Find Description
        elif not found_description and any(keyword in col_lower for keyword in ['desc', 'remark', 'particulars', 'narration', 'name']):
            rename_dict[col] = 'description'
            found_description = True
            
        # 3. Find Amount (Single column format)
        elif 'amount' in col_lower and 'withdrawal' not in col_lower and 'deposit' not in col_lower:
            rename_dict[col] = 'amount'
            
        # 4. Find Withdrawals (Split column format)
        elif 'withdrawal' in col_lower or 'debit' in col_lower:
            withdrawal_col = col
            
        # 5. Find Deposits (Split column format)
        elif 'deposit' in col_lower or 'credit' in col_lower:
            deposit_col = col

    # Apply the new column names
    df = df.rename(columns=rename_dict)

    # If the CSV has split withdrawal/deposit columns, merge them into a single "amount" column
    if withdrawal_col and deposit_col:
        # Strip commas/symbols and convert to numbers
        df[withdrawal_col] = pd.to_numeric(df[withdrawal_col].replace('[\$,]', '', regex=True)).fillna(0)
        df[deposit_col] = pd.to_numeric(df[deposit_col].replace('[\$,]', '', regex=True)).fillna(0)
        
        # Merge logic: if there's a deposit, use it. Otherwise, make the withdrawal negative.
        df['amount'] = df.apply(
            lambda row: row[deposit_col] if row[deposit_col] != 0 else -abs(row[withdrawal_col]), 
            axis=1
        )

    # Final Validation
    required = ['date', 'description', 'amount']
    missing = [k for k in required if k not in df.columns]
    if missing:
        raise ValueError(f"CSV missing mandatory columns: {missing}. Detected: {list(df.columns)}")
        
    # Return a clean list of dictionaries to pass to the AI
    return df[required].to_dict(orient='records')

# 5. Core Upload & Processing Endpoint
@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Invalid file extension.")
        
    try:
        # Step A: Read file bytes and decode safely
        contents = await file.read()
        try:
            text = contents.decode('utf-8')
        except Exception:
            text = contents.decode('latin1')

        # Try to sniff delimiter from a sample; fall back to comma
        sample = text[:8192]
        try:
            sniffer = csv.Sniffer()
            dialect = sniffer.sniff(sample)
            delim = dialect.delimiter
        except Exception:
            delim = ','

        # Normalize line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # Primary read attempt using detected delimiter
        try:
            df = pd.read_csv(io.StringIO(text), sep=delim, engine='python', quoting=csv.QUOTE_MINIMAL, on_bad_lines='warn')
        except Exception:
            # Fallback parsing
            df = pd.read_csv(io.StringIO(text), engine='python', sep=None, on_bad_lines='warn')
            
        normalized_transactions = process_csv_dataframe(df)
        
        # Step B: AI Categorization
        system_prompt = (
            "You are a precise backend financial parsing engine.\n"
            "Your task is to review a list of transactions, identify the merchants, "
            "and map each transaction to exactly one of our 16 core categories:\n"
            f"{CORE_CATEGORIES}\n\n"
            "CRITICAL CLEANING & CATEGORIZATION RULES:\n"
            "1. CLEAN THE VENDOR NAME: Strip out all 'UPI/', reference numbers, and bank jargon. Return ONLY the clean, human-readable name. (e.g., 'UPI/ANAND JAMPALA/6124239288/UPI' MUST become 'ANAND JAMPALA').\n"
            "2. Small round amounts under ₹200 to individuals are typically quick bites or tea stalls. Map these to 'Dining'.\n"
            "3. Output format schema must be strictly enforced as a valid JSON object:\n" 
            '{"transactions": [{"date": "string", "vendor": "string", "amount": float, "category": "string"}]}'
        )
        
        response = client.chat.completions.create(
            model="o4-mini", 
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(normalized_transactions)}
            ],
            max_completion_tokens=20000,
            response_format={"type": "json_object"}
        )
        
        # Step C: Parse AI Output
        ai_raw_data = json.loads(response.choices[0].message.content)
        transactions = ai_raw_data if isinstance(ai_raw_data, list) else ai_raw_data.get("transactions", [])
        
        # Step D: Macro Analysis via Python Engine
        total_outflow = 0.0
        total_inflow = 0.0
        category_totals = {}
        
        for tx in transactions:
            amt = float(tx["amount"])
            cat = tx.get("category", "Miscellaneous")
            if cat not in CORE_CATEGORIES:
                cat = "Miscellaneous"
                tx["category"] = cat
                
            if amt < 0:
                abs_amt = abs(amt)
                total_outflow += abs_amt
                category_totals[cat] = category_totals.get(cat, 0.0) + abs_amt
            else:
                total_inflow += amt

        total_outflow = round(total_outflow, 2)
        total_inflow = round(total_inflow, 2)
        category_totals = {k: round(v, 2) for k, v in category_totals.items()}
        
        highest_cat = {"name": "None", "amount": 0.0, "percentage": 0.0}
        lowest_cat = {"name": "None", "amount": 0.0, "percentage": 0.0}
        
        if category_totals:
            max_cat = max(category_totals, key=category_totals.get)
            min_cat = min(category_totals, key=category_totals.get)
            
            highest_cat = {
                "name": max_cat,
                "amount": category_totals[max_cat],
                "percentage": round((category_totals[max_cat] / total_outflow) * 100, 2) if total_outflow > 0 else 0.0
            }
            lowest_cat = {
                "name": min_cat,
                "amount": category_totals[min_cat],
                "percentage": round((category_totals[min_cat] / total_outflow) * 100, 2) if total_outflow > 0 else 0.0
            }

        sorted_cats = sorted(category_totals.items(), key=lambda x: x[1], reverse=True)
        top_3_categories = [{"category": k, "total_amount": v} for k, v in sorted_cats[:3]]
        
        summary_statement = (
            f"Your highest spending occurred in {highest_cat['name']}, accounting for {highest_cat['percentage']}% of your total expenses. "
            f"Conversely, your lowest spending category was {lowest_cat['name']}, which represented just {lowest_cat['percentage']}% of your overall outflows."
        )
        
        # Step E: Return Master Payload
        return {
            "insights": {
                "summary_statement": summary_statement,
                "total_outflow": total_outflow,
                "total_inflow": total_inflow,
                "highest_category": highest_cat,
                "lowest_category": lowest_cat
            },
            "top_3_categories": top_3_categories,
            "category_totals": category_totals,
            "transactions": transactions
        }
        
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=f"CSV Validation Failure: {str(ve)}")
    except Exception as e:
        msg = str(e)
        if 'Error tokenizing data' in msg or 'Too many columns' in msg or 'Expected' in msg:
            raise HTTPException(status_code=400, detail=f"CSV Parsing Failure: {msg}")
        raise HTTPException(status_code=500, detail=f"Internal Processing Failure: {msg}")

if __name__ == "__main__":
    import uvicorn
    # Automatically bind to system environment port dynamically for cloud containers
    port = int(os.getenv("PORT", 8001))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)