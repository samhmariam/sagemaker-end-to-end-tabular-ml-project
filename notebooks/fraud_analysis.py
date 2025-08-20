"""Jupyter notebook for exploratory fraud detection analysis."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_data():
    """Load and perform initial data exploration."""
    print("📊 Loading fraud detection dataset...")
    
    # Load data
    claims_df = pd.read_csv('../data/claims.csv')
    customers_df = pd.read_csv('../data/customers.csv')
    
    print(f"Claims data shape: {claims_df.shape}")
    print(f"Customers data shape: {customers_df.shape}")
    
    # Merge datasets
    df = claims_df.merge(customers_df, on='policy_id', how='inner')
    print(f"Merged data shape: {df.shape}")
    
    # Basic info
    print("\n📋 Dataset Info:")
    print(df.info())
    
    print("\n📈 Fraud Distribution:")
    fraud_counts = df['fraud'].value_counts()
    fraud_pct = df['fraud'].value_counts(normalize=True) * 100
    
    print(f"Legitimate claims: {fraud_counts[0]} ({fraud_pct[0]:.2f}%)")
    print(f"Fraudulent claims: {fraud_counts[1]} ({fraud_pct[1]:.2f}%)")
    
    return df

def visualize_fraud_patterns(df):
    """Create visualizations to understand fraud patterns."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Fraud Detection Analysis', fontsize=16, fontweight='bold')
    
    # 1. Fraud distribution
    df['fraud'].value_counts().plot(kind='bar', ax=axes[0,0], color=['skyblue', 'salmon'])
    axes[0,0].set_title('Fraud vs Legitimate Claims')
    axes[0,0].set_xlabel('Claim Type (0=Legitimate, 1=Fraud)')
    axes[0,0].set_ylabel('Count')
    
    # 2. Fraud by incident severity
    fraud_by_severity = pd.crosstab(df['incident_severity'], df['fraud'], normalize='index') * 100
    fraud_by_severity.plot(kind='bar', ax=axes[0,1], color=['skyblue', 'salmon'])
    axes[0,1].set_title('Fraud Rate by Incident Severity')
    axes[0,1].set_xlabel('Incident Severity')
    axes[0,1].set_ylabel('Percentage')
    axes[0,1].legend(['Legitimate', 'Fraud'])
    
    # 3. Claim amount distribution
    df.boxplot(column='total_claim_amount', by='fraud', ax=axes[0,2])
    axes[0,2].set_title('Claim Amount Distribution by Fraud')
    axes[0,2].set_xlabel('Fraud (0=Legitimate, 1=Fraud)')
    
    # 4. Fraud by customer age
    df.boxplot(column='customer_age', by='fraud', ax=axes[1,0])
    axes[1,0].set_title('Customer Age Distribution by Fraud')
    axes[1,0].set_xlabel('Fraud (0=Legitimate, 1=Fraud)')
    
    # 5. Fraud by incident type
    fraud_by_type = pd.crosstab(df['incident_type'], df['fraud'], normalize='index') * 100
    fraud_by_type.plot(kind='bar', ax=axes[1,1], color=['skyblue', 'salmon'])
    axes[1,1].set_title('Fraud Rate by Incident Type')
    axes[1,1].set_xlabel('Incident Type')
    axes[1,1].set_ylabel('Percentage')
    axes[1,1].legend(['Legitimate', 'Fraud'])
    
    # 6. Correlation heatmap
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlation_matrix = df[numeric_cols].corr()
    sns.heatmap(correlation_matrix, annot=False, ax=axes[1,2], cmap='coolwarm', center=0)
    axes[1,2].set_title('Feature Correlation Matrix')
    
    plt.tight_layout()
    plt.show()

def feature_importance_analysis(df):
    """Analyze feature importance for fraud detection."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder
    
    # Prepare data
    df_encoded = df.copy()
    categorical_columns = df.select_dtypes(include=['object']).columns
    
    # Encode categorical variables
    le_dict = {}
    for col in categorical_columns:
        le_dict[col] = LabelEncoder()
        df_encoded[col] = le_dict[col].fit_transform(df_encoded[col].astype(str))
    
    # Separate features and target
    X = df_encoded.drop(['fraud', 'policy_id'], axis=1)
    y = df_encoded['fraud']
    
    # Train Random Forest for feature importance
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    # Get feature importances
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Plot feature importance
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(feature_importance)), feature_importance['importance'])
    plt.yticks(range(len(feature_importance)), feature_importance['feature'])
    plt.xlabel('Feature Importance')
    plt.title('Feature Importance for Fraud Detection')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()
    
    print("🔍 Top 10 Most Important Features:")
    print(feature_importance.head(10))
    
    return feature_importance

def advanced_analysis(df):
    """Perform advanced statistical analysis."""
    print("🔬 Advanced Statistical Analysis")
    print("=" * 50)
    
    # Fraud rate by different segments
    print("\n📊 Fraud Rate Analysis by Segments:")
    
    segments = [
        ('incident_severity', 'Incident Severity'),
        ('driver_relationship', 'Driver Relationship'),
        ('authorities_contacted', 'Police Contact'),
        ('customer_education', 'Education Level'),
        ('policy_state', 'Policy State')
    ]
    
    for col, label in segments:
        fraud_rate = df.groupby(col)['fraud'].agg(['count', 'sum', 'mean']).round(4)
        fraud_rate.columns = ['Total_Claims', 'Fraud_Count', 'Fraud_Rate']
        print(f"\n{label}:")
        print(fraud_rate.sort_values('Fraud_Rate', ascending=False))
    
    # Time-based analysis
    print("\n⏰ Time-based Fraud Patterns:")
    
    # Fraud by hour
    fraud_by_hour = df.groupby('incident_hour')['fraud'].mean()
    print("Fraud rate by hour of day:")
    print(fraud_by_hour.sort_values(ascending=False).head(10))
    
    # Fraud by day of week
    fraud_by_dow = df.groupby('incident_dow')['fraud'].mean()
    print("\nFraud rate by day of week (0=Sunday):")
    print(fraud_by_dow.sort_values(ascending=False))
    
    # Risk indicators
    print("\n🚨 Risk Indicator Analysis:")
    risk_indicators = [
        ('num_injuries > 0', df['num_injuries'] > 0),
        ('num_vehicles_involved > 2', df['num_vehicles_involved'] > 2),
        ('high_claim_amount', df['total_claim_amount'] > df['total_claim_amount'].quantile(0.9)),
        ('new_customer', df['months_as_customer'] < 12),
        ('young_driver', df['customer_age'] < 25),
        ('senior_driver', df['customer_age'] > 65)
    ]
    
    for indicator_name, condition in risk_indicators:
        fraud_rate = df[condition]['fraud'].mean()
        total_cases = condition.sum()
        print(f"{indicator_name}: {fraud_rate:.4f} ({total_cases} cases)")

def model_baseline_evaluation(df):
    """Create baseline model evaluation."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, roc_auc_score
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    
    print("🤖 Baseline Model Evaluation")
    print("=" * 50)
    
    # Prepare data
    df_model = df.copy()
    categorical_columns = df_model.select_dtypes(include=['object']).columns
    
    # Encode categorical variables
    for col in categorical_columns:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col].astype(str))
    
    # Separate features and target
    X = df_model.drop(['fraud', 'policy_id'], axis=1)
    y = df_model['fraud']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Models to test
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
    }
    
    results = {}
    for name, model in models.items():
        print(f"\n🔍 {name} Results:")
        
        if name == 'Random Forest':
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        else:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        auc = roc_auc_score(y_test, y_pred_proba)
        print(f"AUC Score: {auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        results[name] = {
            'auc': auc,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
    
    return results

def generate_insights_report(df):
    """Generate comprehensive insights report."""
    print("📋 FRAUD DETECTION INSIGHTS REPORT")
    print("=" * 60)
    
    total_claims = len(df)
    fraud_claims = df['fraud'].sum()
    fraud_rate = fraud_claims / total_claims * 100
    
    print(f"📊 Dataset Overview:")
    print(f"  • Total Claims: {total_claims:,}")
    print(f"  • Fraudulent Claims: {fraud_claims:,}")
    print(f"  • Fraud Rate: {fraud_rate:.2f}%")
    print(f"  • Average Claim Amount: ${df['total_claim_amount'].mean():,.2f}")
    print(f"  • Total Claim Value: ${df['total_claim_amount'].sum():,.2f}")
    
    fraud_loss = df[df['fraud'] == 1]['total_claim_amount'].sum()
    print(f"  • Fraudulent Claim Value: ${fraud_loss:,.2f}")
    print(f"  • Fraud Loss Rate: {fraud_loss / df['total_claim_amount'].sum() * 100:.2f}%")
    
    print(f"\n🚨 Key Risk Factors:")
    high_risk_severity = df[df['incident_severity'].isin(['Major', 'Totaled'])]['fraud'].mean()
    high_risk_claims = df[df['total_claim_amount'] > df['total_claim_amount'].quantile(0.9)]['fraud'].mean()
    new_customer_risk = df[df['months_as_customer'] < 12]['fraud'].mean()
    
    print(f"  • Major/Total Incidents: {high_risk_severity:.1%} fraud rate")
    print(f"  • High-Value Claims (>90th percentile): {high_risk_claims:.1%} fraud rate")
    print(f"  • New Customers (<1 year): {new_customer_risk:.1%} fraud rate")
    
    print(f"\n💡 Business Recommendations:")
    print(f"  1. Implement additional verification for high-severity incidents")
    print(f"  2. Flag new customers for enhanced review")
    print(f"  3. Apply stricter scrutiny to claims > ${df['total_claim_amount'].quantile(0.9):,.0f}")
    print(f"  4. Consider customer behavior patterns in risk assessment")
    print(f"  5. Develop real-time scoring system using identified features")

# Main execution
if __name__ == "__main__":
    # Load and explore data
    df = load_and_explore_data()
    
    # Create visualizations
    visualize_fraud_patterns(df)
    
    # Feature importance analysis
    feature_importance = feature_importance_analysis(df)
    
    # Advanced analysis
    advanced_analysis(df)
    
    # Baseline model evaluation
    model_results = model_baseline_evaluation(df)
    
    # Generate insights report
    generate_insights_report(df)
    
    print("\n✅ Exploratory Analysis Complete!")
    print("📋 Ready for production model development with SageMaker")
