import mysql.connector
from werkzeug.security import generate_password_hash

USERS = [
    {'username':'admin',  'password':'Admin@123', 'full_name':'Administrator', 'email':'admin@bev.com',  'role':'admin'},
    {'username':'user1',  'password':'User@123',  'full_name':'Test User',      'email':'user1@bev.com', 'role':'user'},
]
DB = dict(host='localhost', user='root', password='', database='bev_db')

def create_user(cur, conn, info):
    hashed = generate_password_hash(info['password'])
    cur.execute("SELECT id FROM users WHERE username=%s", (info['username'],))
    if cur.fetchone():
        cur.execute("UPDATE users SET password=%s WHERE username=%s", (hashed, info['username']))
        print(f"  Updated : {info['username']}")
    else:
        cur.execute("""INSERT INTO users (username,password,full_name,email,role)
                       VALUES (%s,%s,%s,%s,%s)""",
                    (info['username'], hashed, info['full_name'], info['email'], info['role']))
        print(f"  Created : {info['username']}")
    conn.commit()

try:
    conn = mysql.connector.connect(**DB)
    cur  = conn.cursor()
    print("="*45)
    print("  BEV Project — Create Users")
    print("="*45)
    for u in USERS:
        create_user(cur, conn, u)
    print()
    print("  admin → Admin@123")
    print("  user1 → User@123")
    print("  Login at: http://localhost:5000")
    print("="*45)
    cur.close(); conn.close()
except Exception as e:
    print(f"Error: {e}")
    print("Make sure XAMPP MySQL is running!")