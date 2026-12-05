# C

The plan for learning C from zero. **The goal is to know C at a professional level:** to write C that other people can use, and to read and change real C codebases. `arke.c` in Arke is one project on this road, not the reason for it. Read only the first section; the rest when its turn comes.

## Right now: Stage 1, the basics of the language

**On hold until I am back home (5 Dec 2026).** Lesson 1 is started (`~/c-course/lesson01`). Continue from there.

- **Source:** the video course I have, [No-Nonsense C Programming](https://hirschdaniel.gumroad.com/l/c-programming). Start from the beginning.
- **Every day:** one lesson. Pause the video, type the code yourself, do the lesson's exercise.
- **How far:** from Lesson 0 to the end of Lesson 5 (six lessons).
- **Files:** under `~/c-course/`, one folder per lesson: `lesson00`, `lesson01`, ... Names in English.
- **Done when:** `stats.c` runs. It prints the mean, the smallest, the largest and the standard deviation of an array of numbers; the results are the same as NumPy's.

First read the course's three written pages: *How to use this course*, *Setup for Linux, macOS, and Windows*, *Course Source Files*. Then the lessons (the numbers are the course's own, starting at 0):

- Lesson 0: C is Text & Compilers
- Lesson 1: Terminals, First Program, Headers and Manpages
- Lesson 2: Code anything using getc and putc
- Lesson 3: Reading and writing files
- Lesson 4: Libraries - Generating Images - Structs and Pointers
- Lesson 5: Arrays & Memory - Coding a Frequency Analyzer

Compile with the command the course shows. If the course types `gcc`, type the same: on a Mac the `gcc` command runs clang too, there is nothing to install.

A few lessons in we will switch to this long command; these flags show errors with their line number. For now it only sits here:

```bash
clang -std=c17 -Wall -Wextra -g -fsanitize=address,undefined main.c -o main
```

```bash
./main
```

If you get stuck: [C Tutor](https://pythontutor.com/c.html) runs the code line by line and draws the variables.

## The whole road

| Stage | Topic | At the end |
|---|---|---|
| **1** | **The basics of the language** | **You write small programs (you are here)** |
| 2 | Pointers and memory | Your own matrix multiplication |
| 3 | Data structures and files | A project of several files |
| Arke | A neural network in C | `arke.c` |
| 4 | Mid-size projects | Two programs of 1000+ lines |
| 5 | Inside the machine | Your own `malloc` |
| 6 | Operating system and network | Your own shell, your own server |
| 7 | Speed | Making things faster by measuring |
| 8 | Mastery | C good enough for others to use |

The "Arke" row is the first big project on the road: about 100–150 hours to get there (an estimate). The road does not end there; it goes on below.

---

## Later stages

No need to read below this line now. When a stage is finished, look at the next one.

### Stage 2: Pointers and memory

- **You learn:** addresses, pointers, `malloc` / `free`, `struct`.
- **Source:** the remaining lessons of the same course, Lesson 6 to 12:
  - Lesson 6: Understanding and Using C Pointers
  - Lesson 7: Debugging
  - Lesson 8: Practical Graphics in C
  - Lesson 9: Dynamic Memory (malloc, realloc & free)
  - Lesson 10: Reinforcing Dynamic Memory Skills with Strings
  - Lesson 11: The const Keyword
  - Lesson 12: Performance Optimization
- **Done when:** a matrix inside a `struct` and `mat_mul`; the result is the same as NumPy's.

### Stage 3: Data structures and files

- **You learn:** dynamic array, linked list, hash table; the `.h` / `.c` split; `Makefile`; `fread`.
- **Source:** [CS50x Week 5](https://cs50.harvard.edu/x/weeks/5/) (free).
- **Done when:** a program that counts words with your own hash table; and reading a file of numbers written by NumPy with `fread`.

### The Arke branch: a neural network in C and `arke.c`

- **Needs first:** Stage 2 (for the small network), Stage 3 (for `arke.c`) and having written backward in NumPy.
- **Source:** van der Oost, [Writing a Neural Network from Scratch in C](https://www.youtube.com/watch?v=hjokQB7zO5Y); then reading Karpathy's [llama2.c](https://github.com/karpathy/llama2.c).
- **Done when:** the logits of `arke.c` are the same as PyTorch's.

### Stage 4: Mid-size projects

- **You do:** two of these.
  - [Build Your Own Text Editor](https://viewsourcecode.org/snaptoken/kilo/): a text editor that runs in the terminal.
  - [Build Your Own Lisp](https://buildyourownlisp.com/): a small programming language.
  - [Let's Build a Simple Database](https://cstack.github.io/db_tutorial/): a small database.
  - A small game with [raylib](https://www.raylib.com/).
- **Done when:** the two projects are on GitHub.

### Stage 5: Inside the machine

- **You learn:** how numbers are stored as bits, how C becomes assembly, the cache.
- **Source:** the [CS:APP](https://csapp.cs.cmu.edu/) book (paid) and its [labs](https://csapp.cs.cmu.edu/3e/labs.html). The labs need Linux: on Windows through [WSL](https://learn.microsoft.com/en-us/windows/wsl/install).
- **Done when:** Malloc Lab, that is, your own `malloc`.

### Stage 6: Operating system and network

- **You learn:** processes, files, threads, sockets.
- **Source:** [Operating Systems: Three Easy Pieces](https://pages.cs.wisc.edu/~remzi/OSTEP/) (free book).
- **Done when:** your own shell and a small server that talks to several people at once.

### Stage 7: Speed

- **You learn:** the cache, SIMD, threads; a before / after number for every claim.
- **Source:** [MIT 6.172](https://ocw.mit.edu/courses/6-172-performance-engineering-of-software-systems-fall-2018/) (free course).
- **Done when:** the tok/s of `arke.c` has been raised, with measurements.

### Stage 8: Mastery

- **You do:** read, write, look at other people's code. No course.
- **Source:** Jens Gustedt, [Modern C](https://gustedt.gitlabpages.inria.fr/modern-c/) (free book).
- **Done when:** your own small library with tests, and a patch accepted into an open-source C project.

---

## Extra sources

Only when you are stuck or want a second explanation.

- **Stages 1–2, a second explanation:** CS50x [Week 1](https://cs50.harvard.edu/x/weeks/1/), [Week 2](https://cs50.harvard.edu/x/weeks/2/), [Week 4](https://cs50.harvard.edu/x/weeks/4/); [Beej's Guide to C](https://beej.us/guide/bgc/).
- **Stages 1–2, practice:** [Exercism, the C track](https://exercism.org/tracks/c).
- **Stage 2, pointers:** [Pointers in C / C++](https://www.youtube.com/watch?v=zuegQmMdy8M) (freeCodeCamp); van der Oost, [Matrix multiplication in C from scratch](https://www.youtube.com/watch?v=zJ4y_JNBRKg).
- **Stage 2, finding bugs:** [AddressSanitizer](https://clang.llvm.org/docs/AddressSanitizer.html), [LLDB tutorial](https://lldb.llvm.org/use/tutorial.html).
- **Stage 3:** [Makefile Tutorial](https://makefiletutorial.com/); as a textbook K. N. King, [C Programming: A Modern Approach](http://knking.com/books/c2/) (paid).
- **The Arke branch:** Tsoding, [Machine Learning in C](https://www.youtube.com/watch?v=PGSba51aRYU) and [nn.h](https://github.com/tsoding/nn.h); Karpathy, [llm.c](https://github.com/karpathy/llm.c).
- **Stage 4:** [Crafting Interpreters](https://craftinginterpreters.com/), [Advent of Code](https://adventofcode.com/), [build-your-own-x](https://github.com/codecrafters-io/build-your-own-x); book: Kernighan & Ritchie, *The C Programming Language* (paid).
- **Stage 5:** [CMU 15-213](https://www.cs.cmu.edu/~213/), [Stanford CS107](https://web.stanford.edu/class/cs107/), [Compiler Explorer](https://godbolt.org/).
- **Stage 6:** [Beej's Guide to Network Programming](https://beej.us/guide/bgnet/), [MIT 6.1810](https://pdos.csail.mit.edu/6.1810/2026/).
- **Stage 7:** Drepper, [What Every Programmer Should Know About Memory](https://www.akkadia.org/drepper/cpumemory.pdf); Casey Muratori, [Computer, Enhance!](https://www.computerenhance.com/) (paid).
- **Stage 8:** Regehr, [Undefined Behavior](https://blog.regehr.org/archives/213); [SEI CERT C](https://cmu-sei.github.io/secure-coding-standards/sei-cert-c-coding-standard/); [cppreference](https://en.cppreference.com/c); Fleury, [Arena Allocator](https://www.dgtlgrove.com/p/untangling-lifetimes-the-arena-allocator); Wellons, [arena tips](https://nullprogram.com/blog/2023/09/27/) and [C style](https://nullprogram.com/blog/2023/10/08/); [libFuzzer](https://llvm.org/docs/LibFuzzer.html), [Valgrind](https://valgrind.org/), [CMake](https://cmake.org/cmake/help/latest/guide/tutorial/index.html).
- **Code to read (small to large):** [kilo](https://github.com/antirez/kilo), [Lua](https://www.lua.org/source/), [stb](https://github.com/nothings/stb), [Redis](https://github.com/redis/redis), [SQLite](https://sqlite.org/src/doc/trunk/README.md), [git](https://github.com/git/git).
- **A compiler on Windows:** [WSL](https://learn.microsoft.com/en-us/windows/wsl/install) or [w64devkit](https://github.com/skeeto/w64devkit).

## Notes

- The links were opened and checked one by one on 25 Nov 2026. King's page opens only with `http://`.
- Claude has not watched the videos or read the books cover to cover. It read the video course's sales page; the lesson titles were taken from Mehmet's screenshot on 29 Nov 2026. The split Stage 1 = Lessons 0–5, Stage 2 = Lessons 6–12 is Claude's suggestion from the titles alone: it has not seen inside the lessons. Lesson 4 touches structs and pointers early; if the boundary turns out wrong, it is corrected here.
- The hours are estimates; no verified Turkish source was found.
- In the Arke notebook (`DEFTER.md`): steps B are Stages 1–2, steps C and D are the Arke branch.
- Purpose (Mehmet, 27 Nov and 5 Dec 2026): learning C is the goal itself, up to a professional level; the part used in Arke is a means. The measure of "professional" in this plan is the end of Stage 8: a tested library of your own and a patch accepted into an open-source C project.
- This file was `C_YOLU.md` (Turkish) until 5 Dec 2026.
