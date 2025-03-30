# Set CMake version for better configuration execution

# add_subdirectory(gallite)

set(ARRAY_HDR
    "array/array.hpp"
    "array/linalg.hpp"
    "array/optimize.hpp"    
    )

set(BASIS_HDR
    "basisfunc/basis.hpp"
    "basisfunc/fourier.hpp"
    "basisfunc/prod.hpp"
    )

set(CORE_HDR
    "core/operator.hpp"
    "core/equation.hpp"
    "core/discrepancies.hpp"
    "core/pythontools.hpp"
    "core/onfunc.hpp"
    )

set(ROOT_HDR
    "gallite.hpp"
    )

set(HDR ${ARRAY_HDR} 
        ${BASIS_HDR}
        ${CORE_HDR}
        ${ROOT_HDR})

target_sources(gallite PUBLIC ${HDR})