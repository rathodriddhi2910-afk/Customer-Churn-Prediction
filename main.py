import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score,recall_score,make_scorer,f1_score,confusion_matrix,precision_score,classification_report
df = pd.read_csv("Dataset/Telco-Customer-Churn.csv")
'''---First 5 Recoreds ----- '''
#print(df.head())

'''--- Shape of Dataset ----- '''
#print(df.shape)

'''--- columns ------ '''
#print(df.columns)

'''--- DataTypes --- '''
#print(df.dtypes)

'''--- missing values ---'''
#print(df.isnull())

'''--- Total missing values ---'''
#print(df.isnull().sum())

'''--- Total duplicate values ---'''
#print(df.duplicated().sum())

'''--- Statistical Summary ---'''
#print(df.describe())

'''--- Unique recored ---'''
#print(df["TotalCharges"].unique()[:20])

'''--- Check the empty values ---'''
#print(df["TotalCharges"].str.strip().eq("").sum())

'''--- Empty record ---'''
#print(df[df["TotalCharges"].str.strip() == ""][["tenure", "MonthlyCharges", "TotalCharges", "Churn"]])

'''--- Fill null values'''
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(),errors="coerce").fillna(0)
#print(df["TotalCharges"].dtypes)
#print(df["TotalCharges"].isnull().sum())
#print(df["TotalCharges"].head())

#print(df["Churn"].value_counts())
#print(df["Churn"].value_counts(normalize=True))

'''----- Relation between churn and contract -----'''
#print(pd.crosstab(df["Churn"],df["Contract"],normalize="columns"))
#print(pd.crosstab(df["Contract"],df["Churn"],normalize="index"))

'''----- Relation checking -----'''
#print(pd.crosstab(df["InternetService"],df["Churn"],normalize="index"))

#print(df.groupby("Churn")["MonthlyCharges"].mean())
#print(df.groupby("Churn")["TotalCharges"].mean())
#print(df.groupby("Churn")["tenure"].mean())

#print(pd.crosstab(df["OnlineSecurity"],df["Churn"],normalize="index"))

'''----method - 2(for memorize)------'''
# X = df.drop(columns=["CustomerId","Churn"])
# y = df["Churn"]

X = df[['gender', 'SeniorCitizen', 'Partner', 'Dependents',
       'tenure', 'PhoneService', 'MultipleLines', 'InternetService',
       'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
       'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling',
       'PaymentMethod', 'MonthlyCharges', 'TotalCharges']]
y = df["Churn"]

#print(X.shape)
#print(y.shape)

X_train,X_test,y_train,y_test = train_test_split(X,y,random_state=42,test_size=0.2)
#print(X_train.shape)
#print(X_test.shape)
#print(y_train.shape)
#print(y_test.shape)

numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

preprocessor = ColumnTransformer(
    transformers= [
        ("num",StandardScaler(),numeric_features),
        ("cat",OneHotEncoder(),categorical_features)
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print(X_train_processed.shape)
print(X_test_processed.shape)

model = LogisticRegression()
model.fit(X_train_processed,y_train)
y_pred = model.predict(X_test_processed)

accuracy = accuracy_score(y_test,y_pred)
print("Accuracy: ",accuracy)

confusion = confusion_matrix(y_test,y_pred)
print("Confusion: ",confusion)

classification = classification_report(y_test,y_pred)
print("Classification: ",classification)

y_prob = model.predict_proba(X_test_processed)[:,1]
print(y_prob[:10])

y_pred_03 = (y_prob >= 0.3).astype(int)
y_pred_03 = pd.Series(y_pred_03).map({0 : "No", 1 : "Yes"})
print("Recall:", recall_score(y_test, y_pred_03, pos_label="Yes"))
print("Precision:", precision_score(y_test, y_pred_03, pos_label="Yes"))
print("F1_score:",f1_score(y_test,y_pred_03,pos_label="Yes"))

print("Threshold 0.5")
print(confusion_matrix(y_test,y_pred))

print("Threshold 0.3")
print(confusion_matrix(y_test,y_pred_03))

model_balanced = LogisticRegression(class_weight="balanced")
model_balanced.fit(X_train_processed,y_train)
y_pred_balanced = model_balanced.predict(X_test_processed)

print("Normal model")
print(confusion_matrix(y_test,y_pred))

print("Balanced model")
print(confusion_matrix(y_test,y_pred_balanced))

print("Normal model")
print(classification_report(y_test,y_pred))

print("Balanced model")
print(classification_report(y_test,y_pred_balanced))

#Logistic Regression Pipeline8
cv_model = Pipeline([
    ("preprocessing",preprocessor),
    ("classifier",LogisticRegression(class_weight="balanced"))
])

cv_score = cross_val_score(cv_model,X_train,y_train,cv=5,scoring="accuracy")
print("CV Score",cv_score)
print("Mean CV Score",cv_score.mean())

recall_scorer = make_scorer(recall_score,pos_label="Yes")
recall_scores = cross_val_score(
    cv_model,
    X_train,
    y_train,
    cv=5,
    scoring=recall_scorer
)

print("Recall Scores:", recall_scores)
print("Mean Recall:", recall_scores.mean())

f1_scorer = make_scorer(f1_score,pos_label="Yes")
f1_scores = cross_val_score(
    cv_model,X_train,y_train,cv=5,scoring=f1_scorer
)
print("F1 scores:",f1_scores)
print("mean f1:",f1_scores.mean())

precision_scorer = make_scorer(precision_score,pos_label="Yes")
precision_scores = cross_val_score(
    cv_model,X_train,y_train,cv=5,scoring=precision_scorer
)

print("Precision scores:",precision_scores)
print("Mean Precision:",precision_scores.mean())

# Random forest pipeline
'''cv_model_1 = Pipeline([
    ("Preprocessing",preprocessor),
    ("Classifier",RandomForestClassifier(class_weight="balanced",random_state=42))
])

recall_scorer = make_scorer(recall_score,pos_label="Yes")
recall_scores = cross_val_score(
    cv_model_1,
    X_train,
    y_train,
    cv=5,
    scoring=recall_scorer
)

print("Recall Scores:", recall_scores)
print("Mean Recall:", recall_scores.mean())

f1_scorer = make_scorer(f1_score,pos_label="Yes")
f1_scores = cross_val_score(
    cv_model_1,X_train,y_train,cv=5,scoring=f1_scorer
)
print("F1 scores:",f1_scores)
print("mean f1:",f1_scores.mean())

precision_scorer = make_scorer(precision_score,pos_label="Yes")
precision_scores = cross_val_score(
    cv_model_1,X_train,y_train,cv=5,scoring=precision_scorer
)

print("Precision scores:",precision_scores)
print("Mean Precision:",precision_scores.mean())'''

#XGBoost Pipeline

'''negative = (y_train == "No").sum()
positive = (y_train == "Yes").sum()

print("Negative",negative)
print("Positive",positive)
calculated = negative/positive
print("scale_pos_weight",calculated)

y_train_xgb = y_train.map({"No": 0, "Yes": 1})
cv_model_2 = Pipeline([
    ("Preprocessing",preprocessor),
    ("Classifier",XGBClassifier(scale_pos_weight=2.766,n_jobs=1,eval_metric="logloss",random_state=42))
])

recall_scorer = make_scorer(recall_score,pos_label=1)
recall_scores = cross_val_score(
    cv_model_2,
    X_train,
    y_train_xgb,
    cv=5,
    scoring=recall_scorer
)

print("Recall Scores:", recall_scores)
print("Mean Recall:", recall_scores.mean())

f1_scorer = make_scorer(f1_score,pos_label=1)
f1_scores = cross_val_score(
    cv_model_2,X_train,y_train_xgb,cv=5,scoring=f1_scorer
)
print("F1 scores:",f1_scores)
print("mean f1:",f1_scores.mean())

precision_scorer = make_scorer(precision_score,pos_label=1)
precision_scores = cross_val_score(
    cv_model_2,X_train,y_train_xgb,cv=5,scoring=precision_scorer
)

print("Precision scores:",precision_scores)
print("Mean Precision:",precision_scores.mean())'''

cv_model.fit(X_train,y_train)
y_pred_final = cv_model.predict(X_test)

print("Final Precision:", precision_score(y_test, y_pred_final, pos_label="Yes"))
print("Final Recall:", recall_score(y_test, y_pred_final, pos_label="Yes"))
print("Final F1:", f1_score(y_test, y_pred_final, pos_label="Yes"))
print(confusion_matrix(y_test, y_pred_final))

joblib.dump(cv_model,"churn_prediction_model.pkl")

loaded_model = joblib.load("churn_prediction_model.pkl")
print(loaded_model)

new_customer = pd.DataFrame([{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 256.5
}])

print(new_customer.shape)
churn_predict = loaded_model.predict_proba(new_customer)
print(churn_predict)
prediction = loaded_model.predict(new_customer)
print(prediction)

churn_probability = loaded_model.predict_proba(new_customer)[:, 1]

custom_prediction = (churn_probability >= 0.95).astype(int)

print(custom_prediction)

def predict_churn(customer_data):
    probabilities = loaded_model.predict_proba(customer_data)
    prediction = loaded_model.predict(customer_data)

    return prediction[0], probabilities[0][0], probabilities[0][1]
result = predict_churn(new_customer)
print(result)
    






