import sqlite3,re
class MemoryBank:
 def __init__(self,path):
  self.path=path
  with sqlite3.connect(path) as db: db.execute('CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY, name TEXT, value TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)')
 def remember(self,name,value):
  if not re.fullmatch('[A-Za-z]+',name) or not re.fullmatch('[a-z]+',value): raise ValueError('Use a single alphabetic name and value')
  with sqlite3.connect(self.path) as db: db.execute('INSERT INTO memories(name,value) VALUES (?,?)',(name.lower(),value))
 def recall(self,name):
  with sqlite3.connect(self.path) as db: row=db.execute('SELECT value FROM memories WHERE name=? ORDER BY id DESC LIMIT 1',(name.lower(),)).fetchone()
  return row[0] if row else None
 def history(self,name):
  with sqlite3.connect(self.path) as db: return db.execute('SELECT value,created FROM memories WHERE name=? ORDER BY id',(name.lower(),)).fetchall()
def question(n,v=0): return [f"What color is {n}'s box?",f"What is the color of {n}'s box?",f"Name the color of {n}'s box."][v]
def key(q):
 m=re.search(r"([A-Za-z]+)'s box",q); return m[1] if m else None
def prompt(q): return 'Q: '+q+'\nA: '
def evidence(q,v): return 'Memory: '+(v or 'missing')+'.\n'+prompt(q)
