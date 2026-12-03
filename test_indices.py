num_streams = ("one", "two")#, "three", "four")
num_tests = 3
ns = len(num_streams)


print('old: one algorithm') 
for i_stream, target in enumerate(num_streams):
    for j in range(num_tests):
        print(i_stream*(ns - 1) + j) 
print('old: two algorithms') 
for i_stream, target in enumerate(num_streams):
    for j in range(num_tests):
        print(ns*num_tests + i_stream*(ns - 1) + j)
print('old: three algorithms') 
for i_stream, target in enumerate(num_streams):
    for j in range(num_tests):
        print(ns*num_tests*2 + i_stream*(ns - 1) + j)





print('new: one algorithm') 
for i_stream, target in enumerate(num_streams):
    for j in range(num_tests):
        print(i_stream*num_tests + j) 
print('new: two algorithms') 
for i_stream, target in enumerate(num_streams):
    for j in range(num_tests):
        print(ns*num_tests + i_stream*num_tests + j)
print('new: three algorithms') 
for i_stream, target in enumerate(num_streams):
    for j in range(num_tests):
        print(ns*num_tests*2 + i_stream*num_tests + j)


num_alg = 3
for a in range(num_alg):
    print('********************') 
    for i_stream, target in enumerate(num_streams):
        for j in range(num_tests):
            print(ns*num_tests*a + i_stream*num_tests + j)

