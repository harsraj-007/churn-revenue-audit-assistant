import sqlite3
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

np.random.seed(42)
random.seed(42)

N_CUSTOMERS = 2000

states_map = {
    "Karnataka": "India", "Maharashtra": "India", "Delhi": "India",
    "Telangana": "India", "Uttar Pradesh": "India", "Rajasthan": "India",
    "Meghalaya": "India", "Kathmandu": "Nepal"
}
states_list = list(states_map.keys())

# 1. db_customer (Exact same columns as video)
customer_ids = [f"{i:04d}-{random.choice(['ORFBO', 'MKNFE', 'TLHLJ', 'IGKFF', 'EXCHZ'])}" for i in range(1, N_CUSTOMERS + 1)]
states = np.random.choice(states_list, N_CUSTOMERS, p=[0.18, 0.18, 0.16, 0.14, 0.12, 0.10, 0.06, 0.06])
countries = [None if random.random() < 0.08 else states_map[s] for s in states]  # 8% missing countries
genders = np.random.choice(["Male", "Female", "Men", "Women"], N_CUSTOMERS, p=[0.46, 0.44, 0.05, 0.05])  # Inconsistent labels
dobs = [(datetime(1975, 1, 1) + timedelta(days=random.randint(0, 11000))).strftime("%Y-%m-%d 00:00:00") for _ in range(N_CUSTOMERS)]

df_customer = pd.DataFrame({
    "customerid": customer_ids,
    "name": [f"Customer_{i}" for i in range(1, N_CUSTOMERS + 1)],
    "country": countries,
    "state": states,
    "gender": genders,
    "dob": dobs,
    "interests": [random.choice(["Movies", "Sports", None, None, None]) for _ in range(N_CUSTOMERS)],
    "pincode": [None] * N_CUSTOMERS  # Empty garbage column like video
})

# 2. db_subscription (Exact same columns as video)
plan_types = np.random.choice(["Basic", "Standard", "Premium"], N_CUSTOMERS, p=[0.35, 0.40, 0.25])
contract_types = np.random.choice(["Monthly", "Annual"], N_CUSTOMERS, p=[0.55, 0.45])
sub_types = np.random.choice(["Organic", "Paid", "Referral"], N_CUSTOMERS, p=[0.45, 0.35, 0.20])

start_dates, renewal_dates, cancel_dates, cancel_reasons = [], [], [], []
monthly_charges, cltvs, churn_scores, is_churned_list = [], [], [], []

for plan, contract in zip(plan_types, contract_types):
    start = datetime(2022, 1, 1) + timedelta(days=random.randint(0, 900))
    renewal = start + timedelta(days=365 if contract == "Annual" else 30)
    
    # Realistic pricing
    charge = {"Basic": random.uniform(8, 12), "Standard": random.uniform(15, 22), "Premium": random.uniform(28, 40)}[plan]
    
    # Realistic churn probability (Basic + Monthly churns more, just like video insights)
    churn_prob = 0.48 if plan == "Basic" else (0.22 if plan == "Standard" else 0.12)
    if contract == "Monthly":
        churn_prob += 0.10
    churned = random.random() < churn_prob
    is_churned_list.append(churned)

    if churned:
        c_date = start + timedelta(days=random.randint(30, 300))
        c_date = min(c_date, datetime(2026, 11, 1))
        cancel_dates.append(c_date.strftime("%Y-%m-%d"))
        cancel_reasons.append(random.choice(["High Price", "Service Issue", "Moved to Competitor", "Billing Dispute"]))
        churn_scores.append(random.randint(72, 98))
    else:
        cancel_dates.append(None)
        cancel_reasons.append(None)
        churn_scores.append(random.randint(5, 68))

    start_dates.append(start.strftime("%Y-%m-%d"))
    renewal_dates.append(renewal.strftime("%Y-%m-%d"))
    monthly_charges.append(round(charge, 2))
    cltvs.append(int(charge * random.randint(12, 48)))

df_subscription = pd.DataFrame({
    "customerid": customer_ids,
    "subscription_start_date": start_dates,
    "subscription_type": sub_types,
    "renewal_date": renewal_dates,
    "plan_type": plan_types,
    "contract_type": contract_types,
    "cancellation_date": cancel_dates,
    "cancellation_reason": cancel_reasons,
    "monthly_charges": monthly_charges,
    "cltv": cltvs,
    "churn_score": churn_scores
})

# 3. db_support (With duplicate customer tickets like video!)
support_rows = []
for cid, churned in zip(customer_ids, is_churned_list):
    # Churned customers complain & escalate much more often
    if (churned and random.random() < 0.72) or (not churned and random.random() < 0.15):
        num_tickets = random.choices([1, 2, 3], weights=[0.65, 0.25, 0.10])[0]
        base_date = datetime(2024, 1, 1) + timedelta(days=random.randint(0, 600))
        for t in range(num_tickets):
            esc = "Y" if (churned and random.random() < 0.80) else ("Y" if random.random() < 0.12 else "N")
            csat = random.randint(10, 40) if esc == "Y" else random.randint(60, 95)
            support_rows.append({
                "customerid": cid,
                "complaint_date": (base_date + timedelta(days=t * 2)).strftime("%Y-%m-%d 00:00:00"),
                "escalations": esc,
                "csat_score": csat,
                "col_1": None,
                "comment": random.choice(["service issue", "demanded refund", "billing error", None])
            })

df_support = pd.DataFrame(support_rows)

# Save to SQLite
conn = sqlite3.connect("customer_churn.db")
df_customer.to_sql("db_customer", conn, if_exists="replace", index=False)
df_subscription.to_sql("db_subscription", conn, if_exists="replace", index=False)
df_support.to_sql("db_support", conn, if_exists="replace", index=False)
conn.close()

print(f"Done! Created customer_churn.db with {len(df_customer)} customers and {len(df_support)} support tickets.")