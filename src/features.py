"""Part A: feature engineering."""
def  build_features(df):
    """Build features for the Swiggy care dataset."""
    
    cleaned_orders = clean_orders(raw_orders)
    cleaned_orders.to_csv("data/processed/orders_features.csv", index=False)
        
    return{
        
    }