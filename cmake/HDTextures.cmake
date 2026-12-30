# Prepare the frozen HD release on the host, including cross-compiled games.
set(S2_RELIEF_TEST_PYTHON "" CACHE FILEPATH "Optional Python with NumPy, Pillow and SciPy for relief authoring tests")
if(S2_RELIEF_TEST_PYTHON)
  find_program(S2_HD_TEST_7ZIP NAMES 7zz 7z 7za)
  if(S2_HD_TEST_7ZIP)
    add_test(NAME HDStorage COMMAND "${S2_RELIEF_TEST_PYTHON}" -B "${root}/diagnostics/HDStorageTests.py")
    get_filename_component(_hd_zip_dir "${S2_HD_TEST_7ZIP}" DIRECTORY)
    set_tests_properties(HDStorage PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_hd_zip_dir}")
  endif()
  add_test(NAME HDUpdatePack COMMAND "${S2_RELIEF_TEST_PYTHON}" -B "${root}/assets/terrain-hd/test_hd_update.py")
  add_test(NAME HDReliefPack COMMAND "${S2_RELIEF_TEST_PYTHON}" -B "${root}/assets/terrain-hd/test_relief.py")
  add_test(NAME HDRoadRuts COMMAND "${S2_RELIEF_TEST_PYTHON}" -B "${root}/assets/terrain-hd/test_ruts.py")
  add_test(NAME HDBushSprites COMMAND "${S2_RELIEF_TEST_PYTHON}" -B "${root}/assets/terrain-hd/test_bush_sprites.py")
  add_test(NAME HDSurfaceRelief COMMAND "${S2_RELIEF_TEST_PYTHON}" -B "${root}/assets/terrain-hd/test_surfaces.py")
  foreach(group IN ITEMS alignment boards edges end flowers layout masonry parts props regions road steps quality uv leaf_streaks)
    add_test(NAME HDRepair_${group} COMMAND "${S2_RELIEF_TEST_PYTHON}" -B
             "${root}/assets/terrain-hd/test_repair_${group}.py")
  endforeach()
endif()

function(s2_build_hd_textures target)
  option(S2_BUILD_HD_TEXTURES "Install the prebuilt HD texture pack beside Game" ON)
  if(NOT S2_BUILD_HD_TEXTURES)
    return()
  endif()
  find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
  add_custom_target(S2HDTextures
    COMMAND "${Python3_EXECUTABLE}" "${root}/packaging/prepare_hd.py"
      --cache "${root}/data/res-hd" --output "$<TARGET_FILE_DIR:${target}>/res-hd"
    COMMENT "Preparing prebuilt HD textures (cached in data/res-hd)"
    VERBATIM)
  add_dependencies(${target} S2HDTextures)
endfunction()
