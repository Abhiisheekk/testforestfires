from flask import Flask, request, render_template
import pickle
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load the trained model and scaler
ridge_model = pickle.load(open('models/RidgeCV.pkl', 'rb'))
scaler = pickle.load(open('models/scaler.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET','POST'])
def predict():
    if request.method == 'POST':
        try:
            Temperature = float(request.form['Temperature'])
            RH = float(request.form['RH'])
            Ws = float(request.form['Ws'])
            Rain = float(request.form['Rain'])
            FFMC = float(request.form['FFMC'])
            DMC = float(request.form['DMC'])
            DC=float(request.form['DC'])
            ISI = float(request.form['ISI'])
            BUI=float(request.form['BUI'])
            Classes = float(request.form['Classes'])
            Region = float(request.form['Region'])

            new_data = np.array([[Temperature, RH, Ws, Rain, FFMC, DMC,DC, ISI,BUI, Classes, Region]])
            new_data_scaled = scaler.transform(new_data)
            result = ridge_model.predict(new_data_scaled)

            return render_template('home.html', results=result[0])
        except Exception as e:
            return f"Error occurred: {str(e)}"
    else:
        return render_template('home.html')   # show empty form on GET

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
