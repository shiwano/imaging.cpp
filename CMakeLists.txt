cmake_minimum_required(VERSION 3.20)
project(imaging VERSION 1.0.0 LANGUAGES C CXX)
option(IMAGING_BUILD_CLI "Build imaging-cli" ON)
option(IMAGING_BUILD_TESTS "Build tests" OFF)
set(IMAGING_GGML_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/ggml" CACHE PATH "ggml sources")
set(GGML_BUILD_TESTS OFF)
set(GGML_BUILD_EXAMPLES OFF)
set(GGML_BUILD_TOOLS OFF)
set(GGML_CCACHE OFF)
if(WIN32 AND NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")
endif()
if(IMAGING_BUILD_SHARED AND NOT BUILD_SHARED_LIBS)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()
add_subdirectory("${IMAGING_GGML_SOURCE_DIR}" ggml EXCLUDE_FROM_ALL)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(IMAGING_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(IMAGING_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(MSVC)
    set(imaging_warnings /W4 $<$<BOOL:${IMAGING_WARNINGS_AS_ERRORS}>:/WX>)
else()
    set(imaging_warnings -Wall -Wextra -Wpedantic -Wformat=2 -Wundef
        $<IF:$<CXX_COMPILER_ID:GNU>,-Wshadow=local,-Wshadow>
        $<$<BOOL:${IMAGING_WARNINGS_AS_ERRORS}>:-Werror>)
endif()
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${imaging_warnings}>")
if(IMAGING_SANITIZE)
    add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

set_source_files_properties(external/utf8proc/utf8proc.c src/models/sam3/tokenizer.cpp
    PROPERTIES COMPILE_DEFINITIONS UTF8PROC_STATIC INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/external/utf8proc")
set(IMAGING_SOURCES
    external/utf8proc/utf8proc.c
    src/core/api.cpp
    src/core/backend.cpp
    src/io/image.cpp
    src/models/sam/model.cpp
    src/models/sam3/model.cpp
    src/models/sam3/video.cpp
    src/models/sam3/tokenizer.cpp
    src/models/dinov2/model.cpp
    src/models/cotracker3/model.cpp
    src/models/git/model.cpp
    src/models/videomae/model.cpp
    src/models/videoprism/model.cpp
    src/models/videoprism/tokenizer.cpp
    src/models/siglip/model.cpp
    src/models/siglip/tokenizer.cpp
    src/models/lama/model.cpp
    src/models/video_depth_anything/model.cpp
    src/models/raft/model.cpp
    src/models/fgt/model.cpp
    src/models/rife/model.cpp
    src/models/transnetv2/model.cpp
    src/models/moge/model.cpp
    src/models/moge/geometry.cpp
    src/models/moge/refiner.cpp
    src/models/depth_anything3/model.cpp
    src/models/rf_detr/model.cpp
    src/models/rf_detr/bytetrack.cpp
    src/models/anyline/model.cpp
    src/models/dwpose/model.cpp
    src/models/dwpose/render.cpp
    src/models/face_landmarker/model.cpp
    src/models/yunet/model.cpp
    src/models/topiq/model.cpp
    src/models/swinir/model.cpp
    src/models/ddcolor/model.cpp
    src/models/matanyone2/model.cpp
    src/models/fastdvdnet/model.cpp
    src/models/nafnet/model.cpp
    src/models/real_cugan/model.cpp
    src/models/realesrgan/model.cpp
    src/models/birefnet/model.cpp
    src/models/vitmatte/model.cpp
    src/models/ben2/model.cpp
    src/models/ben2/foreground.cpp
    src/pipelines/video_inpaint/video.cpp
    src/io/lanczos.cpp
)
option(IMAGING_BUILD_SHARED "Build imaging as a shared library" ${BUILD_SHARED_LIBS})
if(IMAGING_BUILD_SHARED)
    add_library(imaging SHARED ${IMAGING_SOURCES})
else()
    add_library(imaging STATIC ${IMAGING_SOURCES})
endif()
target_compile_features(imaging PUBLIC cxx_std_17)
target_include_directories(imaging PUBLIC include PRIVATE src)
target_compile_definitions(imaging PRIVATE IMAGING_VERSION="${PROJECT_VERSION}")
find_package(Threads REQUIRED)
target_link_libraries(imaging PRIVATE ggml Threads::Threads)
if(IMAGING_BUILD_SHARED)
    if(APPLE)
        target_link_options(imaging PRIVATE "LINKER:-exported_symbol,_imaging_*")
    elseif(UNIX)
        target_link_options(imaging PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/imaging.map")
        set_property(TARGET imaging APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/imaging.map")
    elseif(WIN32)
        target_compile_definitions(imaging PRIVATE IMAGING_EXPORTS)
    endif()
endif()

if(IMAGING_BUILD_CLI)
    find_package(PNG REQUIRED)
    find_package(JPEG REQUIRED)
    add_executable(imaging-cli tools/cli/main.cpp)
    if(MINGW)
        target_link_options(imaging-cli PRIVATE -municode)
    endif()
    target_link_libraries(imaging-cli PRIVATE imaging PNG::PNG JPEG::JPEG)
endif()
if(IMAGING_BUILD_TESTS)
    enable_testing()
    add_executable(test-api tests/api.c)
    target_compile_options(test-api PRIVATE ${imaging_warnings})
    target_link_libraries(test-api PRIVATE imaging)
    add_test(NAME api COMMAND test-api)
    add_executable(test-contracts tests/contracts.cpp)
    target_include_directories(test-contracts PRIVATE src)
    target_link_libraries(test-contracts PRIVATE imaging ggml)
    add_test(NAME contracts COMMAND test-contracts)
    add_executable(test-pending-files tests/pending_files.cpp)
    target_compile_features(test-pending-files PRIVATE cxx_std_17)
    target_include_directories(test-pending-files PRIVATE tools/cli)
    add_test(NAME pending-files COMMAND test-pending-files)
    add_executable(test-geometry tests/geometry.cpp src/models/moge/geometry.cpp)
    target_compile_features(test-geometry PRIVATE cxx_std_17)
    target_include_directories(test-geometry PRIVATE src include)
    target_link_libraries(test-geometry PRIVATE ggml)
    add_test(NAME geometry COMMAND test-geometry)
    add_executable(test-foreground tests/foreground.cpp src/models/ben2/foreground.cpp src/io/lanczos.cpp)
    target_compile_features(test-foreground PRIVATE cxx_std_17)
    target_include_directories(test-foreground PRIVATE src include)
    add_test(NAME foreground COMMAND test-foreground)
    add_executable(test-git tests/git.cpp)
    target_compile_features(test-git PRIVATE cxx_std_17)
    target_include_directories(test-git PRIVATE src)
    add_test(NAME git-wordpiece COMMAND test-git)
    add_executable(test-inpaint tests/inpaint.cpp)
    target_compile_features(test-inpaint PRIVATE cxx_std_17)
    target_include_directories(test-inpaint PRIVATE src)
    add_test(NAME inpaint COMMAND test-inpaint)
    add_executable(test-session tests/session.cpp)
    target_link_libraries(test-session PRIVATE imaging Threads::Threads)
    add_executable(test-trace tests/trace.cpp ${IMAGING_SOURCES})
    if(MINGW)
        target_link_options(test-trace PRIVATE -municode)
    endif()
    target_compile_features(test-trace PRIVATE cxx_std_17)
    target_compile_definitions(test-trace PRIVATE IMAGING_VERSION="${PROJECT_VERSION}")
    target_include_directories(test-trace PRIVATE src include)
    target_link_libraries(test-trace PRIVATE ggml Threads::Threads)
    if(IMAGING_BUILD_CLI AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_test(NAME dispatch COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_dispatch.py")
        add_test(NAME regression-plan COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_regression.py")
        add_test(NAME moge COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_moge.py"
            $<TARGET_FILE:imaging-cli> cpu 6 $<TARGET_FILE:test-session>)
        add_test(NAME moge-3 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_moge.py"
            $<TARGET_FILE:imaging-cli> cpu moge-3 $<TARGET_FILE:test-session>)
        add_test(NAME nafnet COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nafnet.py"
            $<TARGET_FILE:imaging-cli> cpu $<TARGET_FILE:test-session>)
        add_test(NAME realesrgan COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_realesrgan.py"
            $<TARGET_FILE:imaging-cli> cpu $<TARGET_FILE:test-session>)
        add_test(NAME realesrgan-f16 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_realesrgan.py"
            $<TARGET_FILE:imaging-cli> cpu $<TARGET_FILE:test-session> --f16)
        if(GGML_CUDA)
            add_test(NAME nafnet-cuda COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nafnet.py"
                $<TARGET_FILE:imaging-cli> cuda $<TARGET_FILE:test-session> --f16)
            add_test(NAME realesrgan-cuda COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_realesrgan.py"
                $<TARGET_FILE:imaging-cli> cuda $<TARGET_FILE:test-session>)
            add_test(NAME moge-cuda COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_moge.py" $<TARGET_FILE:imaging-cli> cuda)
        endif()
    endif()
endif()
