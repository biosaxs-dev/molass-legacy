"""
    ATSAS/Almerge.py

    Copyright (c) 2016-2023, SAXS Team, KEK-PF
"""
import sys
import os
import glob
import re
import logging
import tempfile
import numpy                as np
import subprocess
from OurSubprocess          import exec_subprocess
from molass_legacy.KekLib.NumpyUtils            import np_loadtxt_robust
from molass_legacy._MOLASS.SerialSettings         import get_setting
from Result                 import Result
from molass_legacy.ATSAS.AutoRg import autorg_exe_array

dataline_re = re.compile( r'^\s*\d' )

# generator to read the result file
def read_data_lines( fh ):
    while True:
        try:
            line = fh.readline()
        except:
            # ignore bad data in the tail comment lines from almerge bug
            # UnicodeDecodeError: 'cp932' codec can't decode byte 0xe7 in position 5699: illegal multibyte sequence
            continue

        if not line:
            break
        if dataline_re.match( line ):
            yield line
        else:
            continue

def atsas_file_load( out_file ):
    fh = open( out_file )
    exz_array = np.loadtxt( read_data_lines(fh) )
    fh.close()
    return exz_array

def write_normalized_data( datafile, c, path ):
    """Write q, I/c, error/c of datafile to path."""
    data, _ = np_loadtxt_robust( datafile )
    data = np.array( data[:,0:3], dtype=float )
    data[:,1:3] /= c
    np.savetxt( path, data )

def restore_output( out_file, scale, parents ):
    """
    Multiply intensity and error in an ALMERGE output file by scale, and put the original file names back
    in place of the temporary ones (parents: temporary path -> original path).
    """
    with open( out_file, encoding='latin-1' ) as fh:
        lines = fh.readlines()

    for k, line in enumerate(lines):
        if dataline_re.match( line ):
            try:
                q, y, e = [ float(v) for v in line.split()[0:3] ]
            except ValueError:
                continue                # e.g. -1.#IND, ALMERGE's NaN: leave the line as ALMERGE wrote it
            lines[k] = ' %.6e  %.6e  %.6e\n' % ( q, y*scale, e*scale )
        else:
            for temp_path, path in parents.items():
                line = line.replace( temp_path, path ).replace( temp_path.replace('/', '\\'), path )
            lines[k] = line

    with open( out_file, 'w', encoding='latin-1', errors='replace' ) as fh:
        fh.writelines( lines )

class AlmergeExecutor:
    def __init__( self ):
        self.exe_path   = None
        if len( autorg_exe_array ) > 0:
            almerge_path = autorg_exe_array[0].replace( 'autorg.exe', 'almerge.exe' )
            if os.path.exists( almerge_path ):
                self.exe_path   = almerge_path

        self.out_line_re    = re.compile( r'(\d+)\s*-\s*(\d+)' )

    def execute( self, c_vector, datafiles, indeces, out_file ):
        """
        Extrapolate to zero concentration with ALMERGE.

        datafiles hold intensities as measured at the concentrations c_vector. ALMERGE expects them divided by the
        concentration (molass-legacy#106), so it is given divided copies. Its output, a profile per unit concentration,
        is written to out_file on the scale of the highest concentration used, which is what the callers expect.
        """
        if self.exe_path is None:
            return None

        self.datafiles  = datafiles
        self.c_vector   = c_vector

        # print( 'indeces=', indeces )
        # print( 'c_vector=', self.c_vector[indeces] )
        used = [ i for i in indeces if self.c_vector[i] > 0 ]
        if len(used) < len(indeces):
            logging.getLogger(__name__).warning( 'ALMERGE: %d frames without a positive concentration are not used', len(indeces) - len(used) )
        if len(used) == 0:
            return None

        if os.path.exists( out_file ):
            os.remove( out_file )       # a failed run must not leave an older result to be read

        with tempfile.TemporaryDirectory() as temp_dir:
            cmd = [ self.exe_path ]
            parents = {}
            for k, i in enumerate(used):
                path = temp_dir.replace( '\\', '/' ) + '/%05d.dat' % k
                write_normalized_data( self.datafiles[i], self.c_vector[i], path )
                parents[path] = self.datafiles[i]
                cmd += [ '-c', '%g' % self.c_vector[i], path ]

            cmd += [ '-z', '-o', out_file ]

            out, err = exec_subprocess( cmd, shell=False )

        out = out.replace( r'\\', r'/' )

        print( out )
        if err != '':
            print( err )
            return None

        out_lines = out.split( '\n' )
        overlap_from_max = None
        for line in out_lines:
            m = self.out_line_re.search( line )
            if m:
                # print( m.group(1), m.group(2) )
                overlap_from = int( m.group(1) )
                if overlap_from_max is None or overlap_from > overlap_from_max:
                    overlap_from_max = overlap_from

        if not os.path.exists( out_file ):
            # TODO: error info
            return None

        restore_output( out_file, max( self.c_vector[i] for i in used ), parents )
        exz_array = atsas_file_load( out_file )

        return Result( exz_array=exz_array, overlap_from_max=overlap_from_max )

    def execute_matrix(self, q, M, E, c_vector, out_file=None):
        from molass_legacy.KekLib.NumpyUtils import np_savetxt

        temp_folder = get_setting('temp_folder')
        datafiles = []
        for k, (data, error)in enumerate(zip(M.T, E.T)):
            file = temp_folder + '/almerge_in_%05d.dat' % k
            datafiles.append(file)
            np_savetxt(file, np.vstack([q, data, error]).T)

        indeces = np.arange(M.shape[1])
        if out_file is None:
            out_file = temp_folder + '/almerge_out.dat'

        return self.execute(c_vector, datafiles, indeces, out_file)
