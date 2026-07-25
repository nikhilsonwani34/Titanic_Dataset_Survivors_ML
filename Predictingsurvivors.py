import joblib
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# PHASE 1: LOAD THE WEAPON (MODEL)
# ==========================================
print("⚡ INITIATING APEX SURVIVAL RADAR (FLEXIBLE MODE) ⚡\n")
try:
    # Yahan apne .joblib/pkl file ka exact naam daalna
    model = joblib.load('Titanic_ops_ML.joblib') 
    print("✅ Weapon Loaded Successfully!\n")
except:
    print("❌ Error: Model file not found. Check the file name.")
    exit()

# ==========================================
# PHASE 2: GATHER TARGET INTEL (WITH DEFAULTS)
# ==========================================
print("--- ENTER PASSENGER DETAILS ---")
print("(Kisi bhi sawal ko skip karne ke liye bas 'Enter' dabayein)\n")

# Tactical helper function to handle empty inputs
def get_input(prompt, default_val, cast_type):
    val = input(prompt).strip()
    if val == "": # Agar user ne bas Enter dabaya
        return default_val
    try:
        return cast_type(val) # Text ko int/float mein convert karna
    except:
        print(f"⚠️ Invalid format. Using default: {default_val}")
        return default_val

# Humne real Titanic data ki "Average/Common" values ko Default rakha hai
pclass = get_input("Passenger Class (1, 2, 3) [Default: 3]: ", 3, int)

sex = input("Gender (male/female) [Default: male]: ").strip().lower()
if sex not in ['male', 'female']: sex = 'male'

age = get_input("Age (in years) [Default: 28.0]: ", 28.0, float)
sibsp = get_input("Number of Siblings/Spouses [Default: 0]: ", 0, int)
parch = get_input("Number of Parents/Children [Default: 0]: ", 0, int)
fare = get_input("Ticket Fare Paid [Default: 32.0]: ", 32.0, float)

embarked = input("Port of Embarkation (C, Q, S) [Default: S]: ").strip().upper()
if embarked not in ['C', 'Q', 'S']: embarked = 'S'

# ==========================================
# PHASE 3: VERIFY INTEL & ENCODE
# ==========================================
print("\n[Data Locked] AI will use these final features:")
print(f"Class: {pclass} | Sex: {sex} | Age: {age} | Fare: {fare} | Sibling/Spouse: {sibsp} | Parents/Child: {parch} | Port: {embarked}")

# Encoding text to 0/1 for the model
sex_male = 1 if sex == 'male' else 0
embarked_q = 1 if embarked == 'Q' else 0
embarked_s = 1 if embarked == 'S' else 0

input_data = pd.DataFrame([[pclass, age, sibsp, parch, fare, sex_male, embarked_q, embarked_s]], 
                          columns=['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'Sex_male', 'Embarked_Q', 'Embarked_S'])

# ==========================================
# PHASE 4: EXECUTE PREDICTION (THE STRIKE)
# ==========================================
print("\n🔍 Analyzing Survival Probability...")

prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0]

print("==========================================")
if prediction == 1:
    print(f"🟢 VERDICT: SURVIVED! (Saved from the icy depths)")
    print(f"Confidence Score: {round(probability[1] * 100, 2)}%")
else:
    print(f"🔴 VERDICT: DID NOT SURVIVE (KIA)")
    print(f"Confidence Score: {round(probability[0] * 100, 2)}%")
print("==========================================")