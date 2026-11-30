import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="Workora | Interactive Analytics Dashboard", page_icon="📊", layout="wide")
BASE = Path(__file__).parent

@st.cache_data
def load(name):
    return pd.read_csv(BASE / name)

web = load("web_traffic_clean.csv")
churn = load("customer_churn_clean.csv")
regional = load("regional_market_clean.csv")
ab = load("checkout_ab_test_clean.csv")

st.title("📊 Workora Interactive Analytics Dashboard")
st.caption("Synthetic learning dataset • Acquisition, engagement, registrations, regional demand, retention and checkout experiment")
st.info("All records are synthetic and are not real Workora business results.")

# Global acquisition filters
with st.sidebar:
    st.header("Dashboard filters")
    sources = sorted(web["Source"].dropna().unique())
    selected_sources = st.multiselect("Traffic source", sources, default=sources)
    regions = sorted(web["Region"].dropna().unique())
    selected_regions = st.multiselect("Traffic region", regions, default=regions)
    devices = sorted(web["DeviceCategory"].dropna().unique())
    selected_devices = st.multiselect("Device", devices, default=devices)

wf = web[web["Source"].isin(selected_sources) & web["Region"].isin(selected_regions) & web["DeviceCategory"].isin(selected_devices)].copy()
if wf.empty:
    st.warning("No web traffic records match the selected filters. Adjust the sidebar filters.")

total_sessions = len(wf)
registered = int((wf["Registered"].str.lower()=="yes").sum()) if total_sessions else 0
reg_rate = registered / total_sessions * 100 if total_sessions else 0
bounce_rate = (wf["Bounced"].str.lower()=="yes").mean()*100 if total_sessions else 0
avg_duration = wf["SessionDurationSec"].mean() if total_sessions else 0

k1,k2,k3,k4 = st.columns(4)
k1.metric("Sessions", f"{total_sessions:,}")
k2.metric("Registrations", f"{registered:,}")
k3.metric("Registration rate", f"{reg_rate:.1f}%")
k4.metric("Bounce rate", f"{bounce_rate:.1f}%")
st.caption(f"Average session duration: {avg_duration:.0f} seconds • Average page views: {wf['PageViews'].mean():.2f}" if total_sessions else "No records selected.")

t1,t2,t3,t4 = st.tabs(["Acquisition & engagement", "Customer retention", "Regional demand", "Checkout A/B test"])

with t1:
    st.subheader("Traffic and registration performance")
    if total_sessions:
        daily = wf.groupby("Date",as_index=False).agg(Sessions=("SessionID","count"), Registrations=("Registered",lambda s:(s.str.lower()=="yes").sum()))
        daily["Date"] = pd.to_datetime(daily["Date"])
        c1,c2 = st.columns(2)
        c1.plotly_chart(px.line(daily,x="Date",y="Sessions",title="Sessions over time",markers=True),use_container_width=True)
        c2.plotly_chart(px.line(daily,x="Date",y="Registrations",title="Registrations over time",markers=True),use_container_width=True)
        c3,c4 = st.columns(2)
        src=wf.groupby("Source",as_index=False).agg(Sessions=("SessionID","count"),Registrations=("Registered",lambda s:(s.str.lower()=="yes").sum()))
        c3.plotly_chart(px.bar(src,x="Source",y="Sessions",color="Source",title="Sessions by traffic source"),use_container_width=True)
        dev=wf.groupby("DeviceCategory",as_index=False).agg(Sessions=("SessionID","count"))
        c4.plotly_chart(px.pie(dev,names="DeviceCategory",values="Sessions",title="Sessions by device",hole=.35),use_container_width=True)
        st.plotly_chart(px.bar(src,x="Source",y="Registrations",title="Registrations by traffic source"),use_container_width=True)
    else:
        st.warning("Select at least one source, region and device.")

with t2:
    st.subheader("Customer churn and retention")
    n=len(churn); churned=int((churn["Churn"].str.lower()=="yes").sum())
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Customers",f"{n:,}")
    c2.metric("Churned",f"{churned:,}")
    c3.metric("Churn rate",f"{churned/n*100:.1f}%" if n else "—")
    c4.metric("Avg monthly charge",f"₹{churn['MonthlyChargesINR'].mean():,.0f}" if n else "—")
    by_contract=churn.groupby("ContractType",as_index=False).agg(ChurnRate=("Churn",lambda s:(s.str.lower()=="yes").mean()*100))
    by_region=churn.groupby("Region",as_index=False).agg(Customers=("CustomerID","count"),ChurnRate=("Churn",lambda s:(s.str.lower()=="yes").mean()*100))
    c1,c2=st.columns(2)
    c1.plotly_chart(px.bar(by_contract,x="ContractType",y="ChurnRate",title="Churn rate by contract type",labels={"ChurnRate":"Churn rate (%)"}),use_container_width=True)
    c2.plotly_chart(px.bar(by_region,x="Region",y="ChurnRate",title="Churn rate by customer region",labels={"ChurnRate":"Churn rate (%)"}),use_container_width=True)
    st.plotly_chart(px.scatter(churn,x="TenureMonths",y="MonthlyChargesINR",color="Churn",title="Tenure vs monthly charges"),use_container_width=True)

with t3:
    st.subheader("Regional market opportunity")
    c1,c2,c3=st.columns(3)
    c1.metric("Market records",f"{len(regional):,}")
    c2.metric("Total monthly search demand",f"{regional['MonthlySearchDemand'].sum():,}")
    c3.metric("Average lead conversion",f"{regional['LeadConversionRate'].mean()*100:.1f}%")
    st.plotly_chart(px.scatter_mapbox(regional,lat="Latitude",lon="Longitude",color="LeadConversionRate",size="MonthlySearchDemand",hover_name="City",hover_data=["State","PopulationSegment","EstimatedAcquisitionCostINR"],zoom=3,height=560,mapbox_style="open-street-map",title="Regional demand and lead conversion map"),use_container_width=True)
    city=regional.groupby("City",as_index=False).agg(SearchDemand=("MonthlySearchDemand","sum"),AvgLeadConversion=("LeadConversionRate","mean"))
    st.plotly_chart(px.bar(city.sort_values("SearchDemand",ascending=False).head(15),x="City",y="SearchDemand",title="Top 15 cities by monthly search demand"),use_container_width=True)

with t4:
    st.subheader("Checkout experiment performance")
    summary=ab.groupby("Variant",as_index=False).agg(Visitors=("VisitorID","count"),Conversions=("Converted",lambda s:(s.str.lower()=="yes").sum()),RevenueINR=("OrderValueINR","sum"))
    summary["ConversionRatePct"]=summary["Conversions"]/summary["Visitors"]*100
    c1,c2,c3=st.columns(3)
    c1.metric("Visitors",f"{len(ab):,}")
    c2.metric("Total conversions",f"{int(summary['Conversions'].sum()):,}")
    c3.metric("Overall conversion rate",f"{(summary['Conversions'].sum()/len(ab)*100):.1f}%")
    c1,c2=st.columns(2)
    c1.plotly_chart(px.bar(summary,x="Variant",y="ConversionRatePct",color="Variant",title="Conversion rate by variant",labels={"ConversionRatePct":"Conversion rate (%)"}),use_container_width=True)
    c2.plotly_chart(px.bar(summary,x="Variant",y="RevenueINR",color="Variant",title="Order value by variant",labels={"RevenueINR":"Order value (₹)"}),use_container_width=True)
    st.dataframe(summary, use_container_width=True, hide_index=True)

with st.expander("View cleaned data previews"):
    d1,d2,d3,d4=st.tabs(["Web traffic","Churn","Regional market","Checkout"])
    d1.dataframe(web.head(100),use_container_width=True)
    d2.dataframe(churn.head(100),use_container_width=True)
    d3.dataframe(regional.head(100),use_container_width=True)
    d4.dataframe(ab.head(100),use_container_width=True)

st.divider()
st.caption("Data preparation: duplicate-key checks, missing-value handling, type validation and documented outlier treatment. See CLEANING_REPORT.md.")
