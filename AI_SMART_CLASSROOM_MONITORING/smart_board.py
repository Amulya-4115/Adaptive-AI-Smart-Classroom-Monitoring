from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

latest_alert = {"name": "", "reason": ""}

@app.route('/')
def home():
    return render_template_string("""
    <html>
    <head>
        <meta http-equiv="refresh" content="2">
        <style>
            body {
                background-color: black;
                color: red;
                text-align: center;
                font-size: 50px;
                font-family: Arial;
            }
        </style>
    </head>
    <body>
        <h1>SMART CLASSROOM ALERT</h1>
        <p>{{name}}</p>
        <p>{{reason}}</p>
    </body>
    </html>
    """, name=latest_alert["name"], reason=latest_alert["reason"])

@app.route('/send_alert', methods=['POST'])
def send_alert():
    data = request.json
    latest_alert["name"] = data["name"]
    latest_alert["reason"] = data["reason"]
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    app.run(port=5001)