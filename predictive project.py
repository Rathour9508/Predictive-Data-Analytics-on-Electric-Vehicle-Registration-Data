import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

sns.set_theme(style="darkgrid")

df = pd.read_csv(
    r"C:\Users\aryan\OneDrive\Documents\Desktop\Filter Row\Electric_Vehicle_Registration_Data.csv"
)

if "ID" in df.columns:
    df.drop("ID", axis=1, inplace=True)

num_cols = df.select_dtypes(include=['int64', 'float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

df[num_cols] = df[num_cols].fillna(df[num_cols].median())
df[cat_cols] = df[cat_cols].fillna("Unknown")

plt.figure(figsize=(10, 4))
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values After Cleaning")
plt.show()

for col in num_cols[:2]:
    plt.figure(figsize=(7, 4))
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()

for col in cat_cols[:2]:
    plt.figure(figsize=(7, 4))
    df[col].value_counts().head(8).plot(kind='bar')
    plt.title(f"Top Categories in {col}")
    plt.xticks(rotation=40)
    plt.show()

cluster_df = df[num_cols].copy()
scaler_cluster = StandardScaler()
cluster_scaled = scaler_cluster.fit_transform(cluster_df)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(cluster_scaled)

pca = PCA(n_components=2)
pca_2d = pca.fit_transform(cluster_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(pca_2d[:, 0], pca_2d[:, 1], c=clusters, cmap="viridis", s=35)
plt.title("K-Means Clusters (PCA Reduced)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()

selected_features = [
    "Vehicle Weight", "Vehicle Year", "Vehicle Declared Gross Weight",
    "Vehicle Recorded GVWR", "Primary Customer State",
    "Vehicle Make", "Registration Usage", "Plate Type",
    "Vehicle Category", "Type"
]

selected_features = [c for c in selected_features if c in df.columns]
df_model = df[selected_features].copy()

plt.figure(figsize=(6, 5))
df_model["Type"].value_counts().plot(kind="pie", autopct='%1.0f%%')
plt.title("Vehicle Type Distribution")
plt.show()

df_model = pd.get_dummies(df_model, drop_first=True)

target = "Type_BEV" if "Type_BEV" in df_model.columns else df_model.columns[-1]

y = df_model[target]
X = df_model.drop(target, axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
num_train_cols = X.select_dtypes(include=['int64', 'float64']).columns

X_train[num_train_cols] = scaler.fit_transform(X_train[num_train_cols])
X_test[num_train_cols] = scaler.transform(X_test[num_train_cols])

tree = DecisionTreeClassifier(max_depth=4, random_state=42)
rf = RandomForestClassifier(n_estimators=120, random_state=42)

tree.fit(X_train, y_train)
rf.fit(X_train, y_train)

pred_tree = tree.predict(X_test)
pred_rf = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

print("\nDecision Tree Accuracy:", accuracy_score(y_test, pred_tree))
print(classification_report(y_test, pred_tree))

print("\nRandom Forest Accuracy:", accuracy_score(y_test, pred_rf))
print(classification_report(y_test, pred_rf))

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.heatmap(confusion_matrix(y_test, pred_tree), annot=True, fmt="d")
plt.title("Decision Tree Confusion Matrix")

plt.subplot(1, 2, 2)
sns.heatmap(confusion_matrix(y_test, pred_rf), annot=True, fmt="d")
plt.title("Random Forest Confusion Matrix")

plt.show()

plt.figure(figsize=(10, 5))
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)[:10]
importances.plot(kind='barh')
plt.title("Top 10 Important Features (Random Forest)")
plt.show()

fpr, tpr, _ = roc_curve(y_test, rf_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest")
plt.legend()
plt.show()

print("\n================ SUMMARY ================")
print(f"Total Rows: {df.shape[0]}")
print(f"Numerical Columns: {len(num_cols)}")
print(f"Categorical Columns: {len(cat_cols)}")
print("Clustering Completed (3 clusters)")
print("Decision Tree + Random Forest Evaluated")
print("Project Finished Successfully!")
