import os
import pymysql
from pymysql.cursors import DictCursor


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_connection():

    host = os.getenv("MYSQL_HOST", "localhost")

    # TiDB Cloud requires secure SSL connection.
    # Local XAMPP does not require SSL.

    connection_options = {}

    if host not in ("localhost", "127.0.0.1"):

        connection_options = {
            "ssl": {
                "ca": "/etc/ssl/certs/ca-certificates.crt"
            },
            "ssl_verify_cert": True,
            "ssl_verify_identity": True
        }

    return pymysql.connect(

        host=host,

        user=os.getenv("MYSQL_USER", "root"),

        password=os.getenv("MYSQL_PASSWORD", ""),

        database=os.getenv("MYSQL_DATABASE", "SmartWasteDB"),

        port=int(os.getenv("MYSQL_PORT", "3306")),

        cursorclass=DictCursor,

        autocommit=True,

        connect_timeout=15,

        **connection_options
    )


# ==========================================
# TEST DATABASE CONNECTION
# ==========================================

def test_connection():

    connection = get_connection()

    try:

        with connection.cursor() as cursor:

            cursor.execute("SELECT DATABASE() AS db_name")

            return cursor.fetchone()

    finally:

        connection.close()


# ==========================================
# CREATE PREDICTION HISTORY TABLE
# ==========================================

def create_history_table():

    connection = get_connection()

    try:

        with connection.cursor() as cursor:

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS prediction_history (

                    id INT AUTO_INCREMENT PRIMARY KEY,

                    detection VARCHAR(50) NOT NULL,

                    prediction VARCHAR(50) NOT NULL,

                    confidence FLOAT NULL,

                    image_name VARCHAR(255),

                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

                )
            """)

        print("Prediction history table created successfully!")

    finally:

        connection.close()


# ==========================================
# SAVE PREDICTION HISTORY
# ==========================================

def save_prediction(
    detection,
    prediction,
    confidence=None,
    image_name=None
):

    connection = get_connection()

    try:

        with connection.cursor() as cursor:

            cursor.execute("""
                INSERT INTO prediction_history
                (
                    detection,
                    prediction,
                    confidence,
                    image_name
                )

                VALUES (%s, %s, %s, %s)

            """, (

                detection,
                prediction,
                confidence,
                image_name

            ))

            return cursor.lastrowid

    finally:

        connection.close()


# ==========================================
# GET ALL PREDICTION HISTORY
# ==========================================

def get_prediction_history():

    connection = get_connection()

    try:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT *

                FROM prediction_history

                ORDER BY created_at DESC

            """)

            return cursor.fetchall()

    finally:

        connection.close()


# ==========================================
# GET WASTE CATEGORIES
# ==========================================

def get_waste_categories():

    connection = get_connection()

    try:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT
                    id,
                    category_name,
                    description,
                    recyclable

                FROM waste_categories

                ORDER BY id

            """)

            return cursor.fetchall()

    finally:

        connection.close()
