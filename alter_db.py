import sqlite3
import os

def alter_database():
    db_path = os.path.join(os.path.dirname(__file__), 'users.db')
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    try:
        cursor.execute("ALTER TABLE users ADD COLUMN profile_pic TEXT")
        print("Successfully added 'profile_pic' column to users table.")
    except sqlite3.OperationalError as e:
        print(f"Column might already exist or another error occurred: {e}")
        
    conn.commit()
    conn.close()

if __name__ == '__main__':
    alter_database()
