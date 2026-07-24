#%%
import pandas as pd

# The exact Titanic dataset RAW link
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

# Loading the dataset directly from the web
df = pd.read_csv(url)

# Print the first 5 rows to confirm
print(df.head())
#%%
print(f"Shape of dataset is{df.shape}")
print(f"\n Description about Dataset is \n{df.describe()}")
#%%
print(f"\nInfo about dataset is \n{df.info()}")
# %%
#Ab technique se missing value wale columns ko find karna hai 
missing_data = df.isnull().sum()
#ab missing ko print karwana hai 
print(missing_data[missing_data>0])
#%%
#and lets fill the missing data now
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
# %%
print(f"Number of survivors = {df['Survived'].value_counts()[1]}")
#ab humko 
#%%
#ab hum drop karte hai unwanted columns ko 
# 'columns=' specify karta hai ki hum columns uda rahe hain, aur [] list pass karta hai
df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'])

# Radar scan to check if they are eliminated
print(df.head())
print(df)
#%%
# Phase 3: Forging Ammo (Categorical Encoding)
# 'drop_first=True' is the shield that protects us from the Dummy Variable Trap!
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

# Radar Scan: Check if 'Sex' and 'Embarked' changed to numbers
print(df.head())
#%%
print(df.info())
print(df.dtypes)
# %%
#yahan se phase 4 Tactical setup wala 
from sklearn.model_selection import train_test_split

# 1. Separate Features (X) - Axis=1 ya columns=[] specify karna zaroori hai!
X = df.drop(columns=['Survived'])

# 2. Separate Target (y)
y = df['Survived']

# 3. Split the troops (80% for training, 20% for testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Radar Scan: Check the shapes of the newly formed squads
print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")
# %%
#abhi humko scaling karke data ko set karna padega
# scaling kyuki humara age column 0 to 20 hai and fare wala column dekho 500 tak hai 
# but trees me scaling ka jarurat nahi padta 
from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train,y_train)
y_pred = rf_model.predict(X_test)
print(y_pred)
#%%
#now evaluation of model begins 
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
our_accuracy = accuracy_score(y_test,y_pred)
print(f"Our accuracy is: {our_accuracy*100}")
y_train_pred = rf_model.predict(X_train)
training_accuracy_score = accuracy_score(y_train,y_train_pred)
print(f"Our training accuracy score is:{training_accuracy_score*100}")
# %%
#confusion matrix banaya jayega
matrix = confusion_matrix(y_test,y_pred)
report = classification_report(y_test,y_pred)
print(report)
# %%
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report # Ensure these are imported

param_grid = {
    'n_estimators': [50, 100, 200],      # Number of trees
    'max_depth': [None, 5, 10, 20],      # Tree ki gehrai
    'min_samples_split': [2, 5, 10]      # Split hone ki strictness
}

# 1. Setup and Train GridSearch
grid_search = GridSearchCV(estimator=rf_model, param_grid=param_grid, cv=5)
grid_search.fit(X_train, y_train)

# 2. Extract the intel (BUG 1 FIXED: Removed extra GridSearchCV wrapper)
print(f"Best Parameters Found: {grid_search.best_params_}\n")
best_rf_model = grid_search.best_estimator_

# 3. Fire at the Targets
y_pred_tuned = best_rf_model.predict(X_test)

# 4. Calculate Accuracy (BUG 2 FIXED: Compared X_test predictions with y_test)
new_accuracy = accuracy_score(y_test, y_pred_tuned)
print(f"Our Tuned Accuracy is: {new_accuracy * 100:.2f}%\n")

# 5. Print the Report (BUG 3 FIXED: Added function brackets and variables)
print("Classification Report (Tuned Model):")
print(classification_report(y_test, y_pred_tuned))
# %%
#ab hum sab featres ke importance ko nikalenge 
scores = best_rf_model.feature_importances_ * 100
#extracting column names
columns = X_train.columns
#final intel report
importance_df = pd.DataFrame({'feature':columns,'importance':scores})
importance_df = importance_df.sort_values(by='importance',ascending=False)
print(f"Features with there importance \n{importance_df}")
#%%
import joblib 

# 1. Secure the actual model (NO QUOTES around best_rf_model)
saved_files = joblib.dump(best_rf_model, 'Titanic_ops_ML.joblib')

# 2. The Verification Check (Checking if the list contains the file name)
if 'Titanic_ops_ML.joblib' in saved_files:
    print("SUCCESS: Your ML Payload is SECURED and SAVED! 🚀")
# %%
