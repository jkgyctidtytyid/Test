import random
import tkinter as tk
from tkinter import ttk

ALPHA, GAMMA = 0.1, 0.6
LIMIT = 20
Q = {(a,b): [0.0,0.0] for a in range(LIMIT+1) for b in range(LIMIT+1)}

def step(state, action, arrivals):
    queues = list(state)
    passed = min(3, queues[action])
    queues[action] -= passed
    raw = [queues[i]+arrivals[i] for i in range(2)]
    reward = -sum(raw)
    return tuple(min(LIMIT,x) for x in raw), reward, passed

def choose(state, epsilon=0):
    if random.random() < epsilon:
        return random.randrange(2)
    values = Q[state]
    return random.choice([i for i in range(2) if values[i] == max(values)])

def arrivals():
    return (random.randint(0,2), random.randint(0,2))

def train():
    for episode in range(1500):
        state = (random.randrange(10), random.randrange(10))
        for _ in range(100):
            action = choose(state, max(.05, .9*(1-episode/1500)))
            nxt, reward, _ = step(state, action, arrivals())
            Q[state][action] += ALPHA*(reward+GAMMA*max(Q[nxt])-Q[state][action])
            state = nxt

class App:
    def __init__(self, root):
        self.root=root
        root.title('Q-Learning Traffic Simulator')
        self.running=False
        self.mode=tk.StringVar(value='Q-Learning')
        bar=ttk.Frame(root,padding=8); bar.pack(fill='x')
        ttk.Button(bar,text='Train AI',command=self.train).pack(side='left')
        ttk.Button(bar,text='Step',command=self.tick).pack(side='left')
        ttk.Button(bar,text='Start / Pause',command=self.toggle).pack(side='left')
        ttk.Button(bar,text='Reset',command=self.reset).pack(side='left')
        ttk.Combobox(bar,textvariable=self.mode,values=['Q-Learning','Fixed timer'],state='readonly',width=15).pack(side='left')
        self.canvas=tk.Canvas(root,width=560,height=420,bg='#79966a'); self.canvas.pack()
        self.info=tk.Label(root,justify='left',font=('Consolas',11)); self.info.pack(pady=8)
        self.reset()
    def train(self):
        train(); self.root.title('Q-Learning Traffic Simulator - trained'); self.draw()
    def reset(self):
        self.running=False; self.state=(8,3); self.t=0; self.wait=0; self.passed=0; self.action=0; self.last=''; self.draw()
    def toggle(self):
        self.running=not self.running
        if self.running: self.loop()
    def loop(self):
        if self.running:
            self.tick(); self.root.after(650,self.loop)
    def tick(self):
        old=self.state
        self.action=choose(old) if self.mode.get()=='Q-Learning' else (self.t//3)%2
        incoming=arrivals(); self.state,r,p=step(old,self.action,incoming)
        self.t+=1; self.wait+=sum(self.state); self.passed+=p
        self.last=f'{old} -> {self.state} | arrivals={incoming} | reward={r}'
        self.draw()
    def draw(self):
        c=self.canvas; c.delete('all')
        c.create_rectangle(220,0,340,420,fill='#414650',outline='')
        c.create_rectangle(0,150,560,270,fill='#414650',outline='')
        for x1,y1,x2,y2 in [(280,0,280,150),(280,270,280,420),(0,210,220,210),(340,210,560,210)]:
            c.create_line(x1,y1,x2,y2,fill='white',dash=(8,8))
        for i,n in enumerate(self.state):
            for j in range(min(n,12)):
                k=j//2
                if i==0:
                    x,y=(290,125-k*22) if j%2==0 else (240,280+k*22)
                    c.create_rectangle(x,y,x+20,y+17,fill='#60a5fa',outline='white')
                else:
                    x,y=(195-k*30,230) if j%2==0 else (350+k*30,170)
                    c.create_rectangle(x,y,x+25,y+18,fill='#f59e0b',outline='white')
        for x,y,axis in [(350,120,0),(190,280,0),(190,120,1),(350,280,1)]:
            c.create_oval(x,y,x+18,y+18,fill='#22c55e' if axis==self.action else '#ef4444',outline='black')
        c.create_text(65,25,text=f'NS: {self.state[0]}',fill='white',font=('Arial',16,'bold'))
        c.create_text(490,25,text=f'EW: {self.state[1]}',fill='white',font=('Arial',16,'bold'))
        q=Q[self.state]
        self.info.config(text=f'Step: {self.t} | Passed: {self.passed} | Mean queue: {self.wait/max(1,self.t):.2f}\nQ(current state): NS={q[0]:.2f}, EW={q[1]:.2f}\n{self.last}')

if __name__=='__main__':
    root=tk.Tk(); App(root); root.mainloop()
