import time
import random
from mpi4py import MPI



# Proces(i)
# {	misli (slucajan broj sekundi);					//ispis: mislim
# 		i 'istovremeno' odgovaraj na zahtjeve!			//asinkrono, s povremenom provjerom (vidi nastavak)
# 	dok (nemam obje vilice) {
# 		posalji zahtjev za vilicom;				//ispis: trazim vilicu (i)
# 		ponavljaj {
# 			cekaj poruku (bilo koju!);
# 			ako je poruka odgovor na zahtjev		//dobio vilicu
# 				azuriraj vilice;
# 			inace ako je poruka zahtjev			//drugi traze moju vilicu
# 				obradi zahtjev (odobri ili zabiljezi);
# 		} dok ne dobijes trazenu vilicu;
# 	}
# 	jedi;								//ispis: jedem
# 	odgovori na postojeće zahtjeve;					//ako ih je bilo
# }



class Philosopher:
    def __init__(self, rank, size):
        #inicijalizacija filozofa
        self.rank = rank
        self.size = size
        self.comm = MPI.COMM_WORLD
        self.hasForks = []
        self.neighbor = []
        self.forkRequest = ["NO REQUEST", "NO REQUEST"]

        #dodjela vilica i susjednih filozofa ovisno o rednom broju filozofa
        if rank == 0:
            self.hasForks = ["dirty", "dirty"]
            self.neighbor = [size - 1, 1]
        elif rank > 0 and rank < size - 1:
            self.hasForks = [None, "dirty"]
            self.neighbor = [rank - 1, rank + 1]
        else:
            self.hasForks = [None, None]
            self.neighbor = [size - 2, 0]


    def forkRequestFulfilment(self, idx):
        #obrada zahtjeva za vilicama
        if self.comm.Iprobe(self.neighbor[idx], 11):
            if self.hasForks[0] == "clean":
                self.forkRequest[0] = "REQUEST"
            elif self.hasForks[0] == "dirty":
                self.comm.recv(source=self.neighbor[idx], tag=11)
                self.comm.send("clean", dest=self.neighbor[idx], tag=21)
                self.hasForks[0] = None

        if self.comm.Iprobe(self.neighbor[idx], 12):
            if self.hasForks[1] == "clean":
                self.forkRequest[1] = "REQUEST"
            elif self.hasForks[1] == "dirty":
                self.comm.recv(source=self.neighbor[idx], tag=12)
                self.comm.send("clean", dest=self.neighbor[idx], tag=22)
                self.hasForks[1] = None


    def Proces(self):
        #razmisljanje filozofa
        print(f"{'\t' * (2 * self.rank)}mislim", flush=True)
        #filozof misli nasumicno dugo vremena
        for _ in range(random.randint(1, 5)):   
            [self.forkRequestFulfilment(x) for x in range(2)] #provjera zahtjeva za vilice
            time.sleep(2)
        [self.forkRequestFulfilment(x) for x in range(2)]

        #pokusaj nabavljanja vilica sve dok ih filozof ne dobije obje
        while None in self.hasForks:
            for idx, fork in enumerate(self.hasForks):
                if fork is None:
                    #ako susjedni filozofi imaju vilicu, obradimo njihove zahtjeve
                    if any(self.comm.Iprobe(source=neighbor) for neighbor in self.neighbor):
                        self.forkRequestFulfilment(0)
                        self.forkRequestFulfilment(1)

                    print(f"{'\t' * (2 * self.rank)}trazim vilicu ({self.neighbor[idx]})", flush=True)
                    #odabir indeksa susjeda kojem saljemo zahtjev
                    var = (idx + 1) % 2
                    #slanje zahtjeva za vilicom susjednom filozofu
                    self.comm.send("dirty", dest=self.neighbor[idx], tag=10+var+1) 

                    while True:
                        if self.comm.Iprobe(source=self.neighbor[idx], tag=20+var+1):
                            self.comm.recv(source=self.neighbor[idx], tag=20+var+1)
                            #ako je susjedni filozof poslao vilicu, oznacimo je kao cistu
                            self.hasForks[idx] = "clean"
                            break
                        elif self.comm.Iprobe(source=self.neighbor[var], tag=10+var+1):
                            #ako susjed trazi vilicu koju mi imamo, obradimo njegov zahtjev
                            self.forkRequestFulfilment(var)

        #filozof pocinje jesti
        print(f"{'\t' * (2 * self.rank)}jedem", flush=True)
        #filozof jede nasumicno dugo vremena
        time.sleep(random.randint(1, 5))
        self.hasForks = ["dirty" for _ in range(2)]

        #provjera i obrada zahtjeva za vilice nakon jela
        for i in range(2):
            if self.forkRequest[i]:
                self.forkRequestFulfilment(i)
                
        self.forkRequest = ["NO REQUEST", "NO REQUEST"]



if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    philosopher = Philosopher(rank, size)
    
    while True:
        philosopher.Proces()
