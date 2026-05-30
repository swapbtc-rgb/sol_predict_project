from dabase import SessionLocal

db = SessionLocal()
users = db.execute("SELECT * FROM users").fetchall()
print(users)
db.close()