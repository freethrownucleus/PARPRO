import time
import random
import math
from mpi4py import MPI



class Board():
    USER = 'U'  #korisnik
    COMPUTER = 'C'  #racunalo


    def __init__(self, width, height):
        #inicijalizacija ploce s praznim mjestima označenim '-'
        self.board = [['-' for x in range(width)] for y in range(height)]
        

    def print_board(self):
        #ispis ploce na ekran
        rows = len(self.board)
        cols = len(self.board[0])

        print()
        print(' '.join(map(str, range(1, cols + 1))))
        print('_' * (2 * cols - 1))

        for i in range(rows - 1, -1, -1):  #iteriraj kroz redove unazad
            print(' '.join(map(str, self.board[i])))
        print()


    def make_move(self, player, column):
        #postavljanje poteza igraca u odabrani stupac
        for i in range(len(self.board)):
            if self.board[i][column - 1] == '-':
                self.board[i][column - 1] = player
                break


    def undo_move(self, column):
        #ponistavanje posljednjeg poteza u odabranom stupcu
        for i in range(len(self.board)):
            if self.board[::-1][i][column - 1] != '-':
                self.board[::-1][i][column - 1] = "-"
                break


    def check_input(self, column):
        #provjera je li stupac slobodan za potez
        return self.board[-1][column - 1] == '-'


    def check_spaces(self):
        #provjera ima li još slobodnih mjesta na ploci
        for column in range(1, len(self.board[0]) + 1):
            if self.check_input(column):
                return True
        return False


    def check_end(self, column):
        #provjera zavrsetka igre nakon poteza u stupcu
        last_i = 0
        for i in range(len(self.board)):
            if self.board[i][column - 1] != '-':
                last_i = i

        player = self.board[last_i][column - 1]

        #smjerovi za provjeru pobjede
        #desno, dolje, dijagonalno desno dolje, dijagonalno lijevo dolje
        directions = [(0, 1), (1, 0), (1, 1), (-1, 1)]  

        for dx, dy in directions:
            count = 1  #broj znakova u nizu (ukljucujuci trenutni znak)
            x, y = last_i, column - 1

            #provjera u jednom smjeru
            while True:
                x += dx
                y += dy
                if x < 0 or x >= len(self.board) or y < 0 or y >= len(self.board[0]):
                    break
                if self.board[x][y] == player:
                    count += 1
                else:
                    break

            x, y = last_i, column - 1

            #provjera u suprotnom smjeru
            while True:
                x -= dx
                y -= dy
                if x < 0 or x >= len(self.board) or y < 0 or y >= len(self.board[0]):
                    break
                if self.board[x][y] == player:
                    count += 1
                else:
                    break

            if count >= 4:
                return True

        return False


    def check_4inarow(self, array, player):
        #provjera niza od 4 znaka u nizu za određenog igraca
        consecutive_count = 0
        for element in array:
            if element == player:
                consecutive_count += 1
                if consecutive_count >= 4:
                    return True
            else:
                consecutive_count = 0
        return False

    

#MPI inicijalizacija
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

#dimenzije ploce
BOARD_WIDTH = 7
BOARD_HEIGHT = 6
TREE_DEPTH = 7

comm.Barrier()


def evaluate(board, last_played, column, depth):
    #procjena trenutne situacije na ploci
    if board.check_end(column):
        return 1 if last_played == Board.COMPUTER else -1

    if depth == 0:
        return 0

    current_player = Board.USER if last_played == Board.COMPUTER else Board.COMPUTER

    total, moves = 0.0, 0.0
    all_wins, all_losses = True, True

    for i in range(BOARD_WIDTH):
        if board.check_input(i + 1):
            moves += 1
            board.make_move(current_player, i + 1)
            result = float(evaluate(board, current_player, i + 1, depth - 1))
            board.undo_move(i + 1)

            all_losses = False if result > -1 else all_losses
            all_wins = False if result != 1 else all_wins

            if result == 1 and current_player == Board.COMPUTER:
                return 1
            if result == -1 and current_player == Board.USER:
                return -1

            total += result

    if all_wins:
        return 1
    if all_losses:
        return -1

    return total / moves if moves > 0 else -1


def shutdown_all_processes():
    #zaustavljanje svih procesa
    for worker in range(1, size):
        comm.send(200, dest=worker)
    exit(0)


def user_move(game):
    #obrada poteza korisnika
    while True:
        try:
            selected_column = int(input("Enter column (1-7) or 0 to quit: "))
            if selected_column == 0:
                print("User quit. Computer wins!")
                shutdown_all_processes()
            if not (1 <= selected_column <= BOARD_WIDTH):
                raise ValueError("Column out of range.")
            if not game.check_input(selected_column):
                raise ValueError("That column is full!")
            break
        except ValueError as e:
            print(f"Invalid input! {e}")

    game.make_move(Board.USER, selected_column)
    game.print_board()

    moves.append(selected_column)

    if game.check_end(selected_column):
        print("User wins!")
        shutdown_all_processes()

    if not game.check_spaces():
        print("No one wins. It's a tie!")
        shutdown_all_processes()

    return game


def make_best_move(game, moves):
    #racunalo igra najbolji potez
    while True:
        move_duration_start = time.time()  #zapocinje mjerenje vremena trajanja poteza
        task_count = BOARD_WIDTH ** int(math.log2(size - 1))  #izracunava ukupan broj zadataka
        tasks = [None] * task_count  #inicijalizira listu zadataka

        for worker in range(1, size):  #priprema i slanje zadataka radnickim procesima
            comm.send(moves, tag=worker - 1, dest=worker)  #salje trenutne poteze radnickim procesima
            tasks[worker - 1] = -2  #postavlja zadatak na cekanje

        while None in tasks or -2 in tasks:  #provjera statusa zadataka dok svi zadaci nisu obradeni
            status = MPI.Status()
            comm.Probe(source=MPI.ANY_SOURCE, status=status)  #provjerava status dolaznih poruka
            message = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG)  #prima poruku od workera
            tasks[status.Get_tag()] = message  #spremi rezultat zadatka
            worker = status.Get_source()

            if None in tasks:  #ako ima jos zadataka, salje sljedeći zadatak workeru
                task = tasks.index(None)
                comm.send(moves, tag=task, dest=worker)
                tasks[task] = -2

        #izracunava kvalitetu poteza na temelju rezultata workera
        move_quality = [sum(tasks[int(len(tasks) * (i / BOARD_WIDTH)):int(len(tasks) * ((i + 1) / BOARD_WIDTH))]) / BOARD_WIDTH for i in range(BOARD_WIDTH)]
        selected_column = move_quality.index(max(move_quality)) + 1  #odabire najbolji potez

        move_duration_end = time.time()  #zavrsava mjerenje vremena
        print("Move duration: ", move_duration_end - move_duration_start, "s")  #ispisuje trajanje poteza

        game.make_move(Board.COMPUTER, selected_column)  #izvrsava najbolji potez na ploci
        game.print_board()
        moves.append(selected_column)  #dodaje potez u listu poteza

        if game.check_end(selected_column):  #provjerava je li igra zavrsena
            print("Computer wins!")
            shutdown_all_processes()

        if not game.check_spaces():  #provjerava je li ploca cijela ispunjena
            print("No one wins. It's a tie!")
            shutdown_all_processes()

        return game, moves


def handle_user_input(game, moves):
    #obrada odabira korisnika
    while True:
        try:
            selected_column = int(input("Enter column (1-7) or 0 to quit: "))
            if selected_column == 0:
                print("User quit. Computer wins!")
                shutdown_all_processes()
            if not (1 <= selected_column <= BOARD_WIDTH):
                raise ValueError("Column out of range.")
            if not game.check_input(selected_column):
                raise ValueError("That column is full!")
            break
        except ValueError as e:
            print(f"Invalid input! {e}")

    game.make_move(Board.USER, selected_column)
    game.print_board()
    moves.append(selected_column)

    if game.check_end(selected_column):
        print("User wins!")
        shutdown_all_processes()

    if not game.check_spaces():
        print("No one wins. It's a tie!")
        shutdown_all_processes()

    return game, moves


def worker_process():
    #worker proces koji obraduje zadatke
    players = [Board.COMPUTER, Board.USER]
    while True:
        status = MPI.Status()
        moves = comm.recv(source=0, status=status)  #prima zadatke od glavnog (master) procesa

        if isinstance(moves, int):  #provjera je li primljena poruka za izlaz
            exit(0)

        tag = status.Get_tag() + 1  #dobiva oznaku zadatka
        board = Board(BOARD_WIDTH, BOARD_HEIGHT)  #kreira novu plocu
        for i in range(len(moves)):
            board.make_move(players[i % 2], int(moves[i]))  #izvrsava poteze na ploci

        moves_count = int(math.log2(size - 1))
        input_array = []

        selected_column = tag % BOARD_WIDTH
        if selected_column == 0:
            selected_column = BOARD_WIDTH
        input_array.append(selected_column)

        for i in range(1, moves_count):  #generira slijed poteza
            selected_column = ((tag - 1) // (BOARD_WIDTH ** i)) % BOARD_WIDTH + 1
            input_array.append(selected_column)

        input_array.reverse()
        last_player = Board.COMPUTER
        played = []
        result = 0

        for i in range(len(input_array)):
            if board.board[BOARD_HEIGHT - 1][input_array[i] - 1] == '-':  #provjerava je li potez moguc
                board.make_move(players[i % 2], input_array[i])
                played.append(input_array[i])
                last_player = players[i % 2]
            else:
                for j in played:
                    board.undo_move(j)  #ponistava poteze ako nije moguce igrati
                comm.send(-1, dest=0, tag=tag - 1)  #salje rezultat nazad glavnom (master) procesu
                result = -1
                break

            if board.check_end(input_array[i]):  #provjerava je li igra zavrsena
                for j in played:
                    board.undo_move(j)
                outcome = 1 if i % 2 == 0 else -1
                comm.send(outcome, dest=0, tag=tag - 1)  #salje rezultat nazad glavnom (master) procesu
                result = outcome
                break

        if result != 0:
            continue

        depth = TREE_DEPTH - (int(math.log2(size - 1)) + 1)
        best_result = -1
        best_column = -1

        while best_result == -1 and depth > 0:
            best_result = -1
            best_column = -1

            for column in range(1, BOARD_WIDTH + 1):  #trazi najbolji potez
                if board.check_input(column):
                    if best_column == -1:
                        best_column = column

                    last_player = Board.USER if last_player == Board.COMPUTER else Board.COMPUTER
                    board.make_move(last_player, column)
                    result = evaluate(board, last_player, column, depth)
                    board.undo_move(column)

                    if best_result < result or (result == best_result and random.randint(1, 2) % 2 == 0):
                        best_result = result
                        best_column = column

            depth //= 2

        for j in played:
            board.undo_move(j)  #ponistava poteze

        comm.send(best_result, dest=0, tag=tag - 1)  #salje rezultat nazad glavnom (master) procesu


        

if rank == 0:
    game = Board(BOARD_WIDTH, BOARD_HEIGHT)
    moves = []

    if size == 1:
        while True:
            move_duration_start = time.time()

            for column in range(1, BOARD_WIDTH + 1):
                if game.check_end(column):
                    print("Game over!")
                    shutdown_all_processes()

            depth = TREE_DEPTH - 1
            best_result = -1
            best_column = -1

            while best_result == -1 and depth > 0:
                best_result = -1
                best_column = -1

                for column in range(1, BOARD_WIDTH + 1):
                    if game.check_input(column):
                        if best_column == -1: 
                            best_column = column

                        game.make_move(Board.COMPUTER, column)
                        result = evaluate(game, Board.COMPUTER, column, depth)
                        game.undo_move(column)

                        if best_result < result or (result == best_result and random.randint(1, 2) % 2 == 0):
                            best_result = result
                            best_column = column

                depth //= 2

            move_duration_end = time.time()
            print("Move duration: ", move_duration_end - move_duration_start, "s")

            game.make_move(Board.COMPUTER, best_column)
            game.print_board()

            game, moves = handle_user_input(game, moves)

    else:
        while True:
            game, moves = make_best_move(game, moves)
            game, moves = handle_user_input(game, moves)

else:
    worker_process()
