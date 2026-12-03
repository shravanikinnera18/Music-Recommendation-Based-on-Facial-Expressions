
import requests

url = "http://127.0.0.1:5001/scan-emotion"

try:
    response = requests.get(
        url,
        timeout=60
    )

    print("Status Code:", response.status_code)
    print("Response:", response.json())

except requests.exceptions.RequestException as error:
    print("Connection error:", error)
