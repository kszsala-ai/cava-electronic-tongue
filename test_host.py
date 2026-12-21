"""Streamlit AppTest verifies password, component registration and Python request dispatch."""
import unittest
from streamlit.testing.v1 import AppTest
from test_backend import request
class HostTest(unittest.TestCase):
    def test_password_and_training(self):
        at=AppTest.from_file("app.py",default_timeout=30)
        at.secrets["APP_PASSWORD"]="test-password-not-for-deployment"
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("component_instance")),0)
        at.text_input(key="cava_password").set_value("wrong")
        at.button[0].click().run()
        self.assertEqual(at.error[0].value,"Nieprawidłowe hasło.")
        at.text_input(key="cava_password").set_value("test-password-not-for-deployment")
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("component_instance")),1)
        at.session_state["cava_original_frontend"]=request("ridge")
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["cava_reply"]["result"]["outs"],list(range(6)))
if __name__=="__main__":unittest.main()
