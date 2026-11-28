"""OS1's bounded habitat: real neural inference, persistent memory, dream planning."""
import argparse
import json
import re
import sqlite3
from pathlib import Path
from chat import Lint

ROOT = Path(__file__).resolve().parent

class Habitat:
    def __init__(self, database):
        self.database = database
        with sqlite3.connect(database) as db:
            db.execute('CREATE TABLE IF NOT EXISTS observations (id INTEGER PRIMARY KEY, subject TEXT NOT NULL, value TEXT NOT NULL, source TEXT NOT NULL, UNIQUE(subject,value,source))')
            db.execute('CREATE TABLE IF NOT EXISTS encounters (id INTEGER PRIMARY KEY, question TEXT, decision TEXT, retrieved TEXT, answer TEXT)')

    def observe(self, subject, value, source):
        if not all(re.fullmatch(r'[A-Za-z]+', x) for x in (subject,value,source)):
            raise ValueError('Use alphabetic subject, value and source labels.')
        with sqlite3.connect(self.database) as db:
            db.execute('INSERT OR IGNORE INTO observations(subject,value,source) VALUES (?,?,?)', (subject.lower(),value.lower(),source.lower()))

    def dream_plan(self):
        with sqlite3.connect(self.database) as db:
            rows = db.execute('SELECT subject,value,source FROM observations ORDER BY subject,value,source').fetchall()
        groups = {}
        for subject,value,source in rows:
            groups.setdefault(subject, {}).setdefault(value,set()).add(source)
        plan = {'candidates': {}, 'deferred': {}}
        for subject,values in groups.items():
            evidence = {v: sorted(s) for v,s in values.items()}
            if len(values) != 1:
                plan['deferred'][subject] = {'reason':'conflict','evidence':evidence}
            elif len(next(iter(values.values()))) < 3:
                plan['deferred'][subject] = {'reason':'insufficient distinct sources','evidence':evidence}
            else:
                plan['candidates'][subject] = evidence
        return plan

    def ask(self, checkpoint, question):
        result = Lint(checkpoint=checkpoint,database=self.database).ask(question)
        with sqlite3.connect(self.database) as db:
            db.execute('INSERT INTO encounters(question,decision,retrieved,answer) VALUES (?,?,?,?)',tuple(result[k] for k in ('question','decision','retrieved','answer')))
        return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--database', default=str(ROOT/'memory.sqlite'))
    p.add_argument('--checkpoint', default=str(ROOT/'lint.pt'))
    sub = p.add_subparsers(dest='command',required=True)
    a = sub.add_parser('ask'); a.add_argument('question')
    o = sub.add_parser('observe'); o.add_argument('subject'); o.add_argument('value'); o.add_argument('source')
    sub.add_parser('dream-plan')
    args = p.parse_args(); h = Habitat(args.database)
    if args.command == 'observe':
        h.observe(args.subject,args.value,args.source); result = {'recorded':True}
    elif args.command == 'dream-plan': result = h.dream_plan()
    else: result = h.ask(args.checkpoint,args.question)
    print(json.dumps(result,indent=2))

if __name__ == '__main__': main()
